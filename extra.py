import argparse
import copy
import gc
import threading
import time

import psutil
import torch
from torch.ao.quantization import quantize_dynamic
from transformers import WhisperProcessor
from transformers.utils import logging

from run import MODEL, ROOT, features, load, read, save, sync
from table import quality, latency


def tensor_bytes(value, seen):
    if isinstance(value, torch.Tensor):
        pointer = value.untyped_storage().data_ptr()
        if pointer in seen:
            return 0
        seen.add(pointer)
        return value.untyped_storage().nbytes()
    if isinstance(value, dict):
        return sum(tensor_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item, seen) for item in value)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['mps_fp16', 'cpu_fp32', 'cpu_int8', 'encoder28', 'both28'])
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    logging.set_verbosity_error()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = load(28 if args.variant == 'both28' else 32)
    start = time.perf_counter()
    removed = []
    if args.variant in ['mps_fp16', 'encoder28', 'both28']:
        if args.variant != 'mps_fp16':
            removed = [7, 13, 18, 24]
            # тут укорачиваем энкодер
            model.model.encoder.layers = torch.nn.ModuleList([layer for index, layer in enumerate(model.model.encoder.layers) if index not in removed])
            model.config.encoder_layers = 28
        device = 'mps'
        dtype = torch.float16
        model.to(device)
    else:
        device = 'cpu'
        dtype = torch.float32
        model.float()
        if args.variant == 'cpu_int8':
            torch.backends.quantized.engine = 'qnnpack'
            # тут сжимаем веса на цпу
            model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    model.eval().requires_grad_(False)
    processor = WhisperProcessor.from_pretrained(MODEL, local_files_only=True, language='russian', task='transcribe')
    config = copy.deepcopy(model.generation_config)
    for key, value in {'language': 'russian', 'task': 'transcribe', 'forced_decoder_ids': None, 'do_sample': False, 'num_beams': 1, 'max_new_tokens': 128, 'max_length': 20, 'return_timestamps': False, 'use_cache': True, 'condition_on_prev_tokens': False}.items():
        setattr(config, key, value)
    # отдельно считаем сколько места занимают веса
    state = model.state_dict()
    storage_bytes = tensor_bytes(state, set())
    quantized_layers = sum('quantized.dynamic' in type(module).__module__ for module in model.modules())
    if args.variant == 'cpu_int8':
        assert quantized_layers > 0
        destination = ROOT / 'experiments' / 'merged' / 'cpu_int8.pt'
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, destination)
    del state
    gc.collect()
    info = {'variant': args.variant, 'device': device, 'dtype': str(dtype), 'encoder_layers': model.config.encoder_layers, 'decoder_layers': model.config.decoder_layers, 'removed_encoder_layers': removed, 'weight_tensor_storage_bytes': storage_bytes, 'quantized_linear_modules': quantized_layers, 'setup_seconds': time.perf_counter() - start, 'cpu_threads': 4, 'completed': False, 'split': 'validation', 'sampling': 'first rows of validation; exploratory one-pass measurement'}
    info['weight_format'] = 'dynamic INT8 linear weights, other weights FP32' if args.variant == 'cpu_int8' else str(dtype)
    info['quantization_engine'] = 'qnnpack' if args.variant == 'cpu_int8' else None
    info['checkpoint_bytes'] = destination.stat().st_size if args.variant == 'cpu_int8' else None
    save(ROOT / 'experiments' / 'extra' / (args.variant + '_info.json'), info)
    rows = read('validation')[:args.limit]
    inputs = {row['id']: features(processor, row) for row in rows}
    def request(values):
        values, mask = values
        sync(device)
        begin = time.perf_counter()
        output = model.generate(input_features=values.to(device=device, dtype=dtype), attention_mask=mask.to(device), generation_config=config)
        sync(device)
        elapsed = time.perf_counter() - begin
        tokens = output[0].cpu().tolist()
        prediction = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        return prediction, tokens, elapsed
    with torch.inference_mode():
        for row in read('train')[:2]:
            request(features(processor, row))
        done = threading.Event()
        memory = []
        def monitor():
            process = psutil.Process()
            while not done.is_set():
                point = {'rss_bytes': process.memory_info().rss}
                if device == 'mps':
                    point['mps_live_bytes'] = torch.mps.current_allocated_memory()
                    point['mps_driver_bytes'] = torch.mps.driver_allocated_memory()
                memory.append(point)
                done.wait(0.02)
        thread = threading.Thread(target=monitor)
        thread.start()
        predictions = []
        try:
            for index, row in enumerate(rows):
                prediction, tokens, seconds = request(inputs[row['id']])
                predictions.append({'id': row['id'], 'reference': row['text'], 'prediction': prediction, 'duration_seconds': row['duration_seconds'], 'seconds': seconds, 'tokens': tokens, 'text_tokens': sum(token < 50257 for token in tokens), 'hit_token_limit': len(tokens) >= 128})
                save(ROOT / 'experiments' / 'extra' / (args.variant + '_predictions.json'), predictions)
                print(args.variant, index + 1, '/', len(rows), round(seconds, 3), prediction, flush=True)
        finally:
            done.set()
            thread.join()
    info.update(completed=True, files=len(predictions), **quality(predictions), **latency(predictions), sampled_memory_peak={key: max(row[key] for row in memory) for key in memory[0]})
    save(ROOT / 'experiments' / 'extra' / (args.variant + '_info.json'), info)
    print('complete', info, flush=True)


if __name__ == '__main__':
    main()
