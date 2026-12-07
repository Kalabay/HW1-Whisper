from pathlib import Path
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')

import psutil
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.utils import logging

ROOT = Path(__file__).resolve().parent
LAYERS = [32, 28, 24]
MODEL = ROOT / 'models' / 'whisper-large-v3'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read(split):
    name = 'golos-' + split
    return [json.loads(line) for line in (ROOT / 'manifests' / (name + '.jsonl')).read_text('utf-8').splitlines()]


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def model_path(count):
    return MODEL if count == 32 else ROOT / 'models' / ('whisper-decoder-' + str(count))


def load(count):
    model = WhisperForConditionalGeneration.from_pretrained(model_path(count), dtype=torch.float16, attn_implementation='sdpa', local_files_only=True)
    assert len(model.model.encoder.layers) == 32
    assert len(model.model.decoder.layers) == count
    assert model.config.decoder_layers == count
    for index, layer in enumerate(model.model.decoder.layers):
        assert layer.self_attn.layer_idx == layer.encoder_attn.layer_idx == index
    return model.eval().requires_grad_(False)


def prepare(count):
    if count == 32:
        return
    assert count in [30, 28, 24]
    model = load(32)
    before = sum(parameter.numel() for parameter in model.parameters())
    block_size = sum(parameter.numel() for parameter in model.model.decoder.layers[0].parameters())
    # выбираем какие слои убрать
    removed = [round(1 + (index + 1) * 29 / (33 - count)) for index in range(32 - count)]
    kept = [index for index in range(32) if index not in removed]
    assert len(kept) == count and kept[:2] == [0, 1] and kept[-2:] == [30, 31]
    # тут убираем лишние слои
    model.model.decoder.layers = torch.nn.ModuleList([model.model.decoder.layers[index] for index in kept])
    for index, layer in enumerate(model.model.decoder.layers):
        layer.self_attn.layer_idx = index
        layer.encoder_attn.layer_idx = index
    model.config.decoder_layers = count
    model.config.kept_decoder_layers = kept
    model.config._name_or_path = 'openai/whisper-large-v3'
    positions = {old: new for new, old in enumerate(kept)}
    model.generation_config.alignment_heads = [[positions[layer], head] for layer, head in model.generation_config.alignment_heads if layer in positions]
    after = sum(parameter.numel() for parameter in model.parameters())
    assert before - after == (32 - count) * block_size
    path = model_path(count)
    model.save_pretrained(path, safe_serialization=True, max_shard_size='4GB')
    metadata = {'decoder_layers': count, 'kept_layers': kept, 'removed_layers': removed, 'parameters_before': before, 'parameters_after': after, 'removed_parameters': before - after, 'block_parameters': block_size, 'weight_bytes': sum(p.stat().st_size for p in path.glob('*.safetensors')), 'fine_tuning': False}
    save(ROOT / 'results' / ('pruning_' + str(count) + '.json'), metadata)
    del model
    gc.collect()
    restored = load(count)
    assert sum(parameter.numel() for parameter in restored.parameters()) == after
    print('pruning ready', count, 'removed', removed, 'parameters', after, flush=True)


def features(processor, row):
    # готовим звук для модели
    audio, rate = sf.read(ROOT / row['audio'], dtype='float32')
    assert rate == 16000 and audio.ndim == 1 and len(audio) > 0
    inputs = processor(audio, sampling_rate=rate, return_tensors='pt', return_attention_mask=True)
    return inputs.input_features, inputs.attention_mask


def generate(model, processor, inputs, config, device):
    # ждём пока закончатся вычисления и засекаем время
    sync(device)
    start = time.perf_counter()
    values, mask = inputs
    output = model.generate(input_features=values.to(device=device, dtype=torch.float16), attention_mask=mask.to(device), generation_config=config)
    sync(device)
    elapsed = time.perf_counter() - start
    tokens = output[0].cpu().tolist()
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    return text, tokens, elapsed


def fixed_work(model, processor, rows, device):
    results = []
    for row in rows[:8]:
        values, mask = features(processor, row)
        values = values.to(device=device, dtype=torch.float16)
        ids = processor.tokenizer(row['text']).input_ids
        ids = torch.tensor((ids * (32 // len(ids) + 1))[:32], device=device).unsqueeze(0)
        sync(device)
        start = time.perf_counter()
        encoded = model.model.encoder(values).last_hidden_state
        sync(device)
        encoder_seconds = time.perf_counter() - start
        for repeat in range(3):
            cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
            sync(device)
            start = time.perf_counter()
            for index in range(32):
                model.model.decoder(input_ids=ids[:, index:index + 1], encoder_hidden_states=encoded, cache=cache, use_cache=True)
            sync(device)
            elapsed = time.perf_counter() - start
            assert cache.get_seq_length() == 32
            results.append({'id': row['id'], 'repeat': repeat + 1, 'steps': 32, 'encoder_seconds': encoder_seconds, 'decoder_seconds': elapsed, 'cache_layers': len(cache.self_attention_cache.layers)})
        print('fixed work', row['id'], flush=True)
    return results


def measure(args, count, repeat):
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    assert device != 'cpu', 'this FP16 experiment needs MPS or CUDA'
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = load(count).to(device)
    processor = WhisperProcessor.from_pretrained(MODEL, local_files_only=True, language='russian', task='transcribe')
    config = copy.deepcopy(model.generation_config)
    config.language = 'russian'
    config.task = 'transcribe'
    config.forced_decoder_ids = None
    config.do_sample = False
    config.num_beams = 1
    config.max_new_tokens = 128
    config.max_length = 20
    config.return_timestamps = False
    config.use_cache = True
    config.condition_on_prev_tokens = False
    rows = read(args.split)
    if args.limit:
        rows = rows[:args.limit]
    random.Random(42 + repeat).shuffle(rows)
    prepared = {row['id']: features(processor, row) for row in rows}
    config_dict = config.to_dict()
    folder = ROOT / 'results' / ('fixed' if args.fixed_only else args.split) / ('layers_' + str(count))
    prefix = ('pilot_' if args.limit else 'round_') + str(repeat)
    metadata = {'decoder_layers': count, 'encoder_layers': 32, 'parameters': sum(p.numel() for p in model.parameters()), 'weight_bytes': sum(p.stat().st_size for p in model_path(count).glob('*.safetensors')), 'device': device, 'dtype': 'float16', 'attention': 'sdpa', 'split': args.split, 'repeat': repeat, 'limit': args.limit, 'files': len(rows), 'seed': 42, 'cpu_threads': 4, 'platform': platform.platform(), 'python': platform.python_version(), 'cpu': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip() if sys.platform == 'darwin' else platform.processor(), 'memory_bytes': psutil.virtual_memory().total, 'versions': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'soundfile', 'jiwer', 'num2words']}, 'config': config_dict, 'completed': False}
    save(folder / (prefix + '_info.json'), metadata)
    with torch.inference_mode():
        # сначала прогреваем модель
        for row in read('train')[:2]:
            generate(model, processor, features(processor, row), config, device)
        if args.fixed or args.fixed_only:
            save(folder / (prefix + '_fixed.json'), fixed_work(model, processor, sorted(rows, key=lambda row: row['id']), device))
        if args.fixed_only:
            metadata['completed'] = True
            metadata['purpose'] = 'fixed decoder work on validation inputs'
            save(folder / (prefix + '_info.json'), metadata)
            return
        process = psutil.Process()
        samples = []
        done = threading.Event()
        def monitor():
            while not done.is_set():
                point = {'rss_bytes': process.memory_info().rss}
                if device == 'mps':
                    point.update(mps_live_bytes=torch.mps.current_allocated_memory(), mps_driver_bytes=torch.mps.driver_allocated_memory())
                samples.append(point)
                done.wait(0.02)
        thread = threading.Thread(target=monitor)
        thread.start()
        results = []
        try:
            for index, row in enumerate(rows):
                prediction, tokens, seconds = generate(model, processor, prepared[row['id']], config, device)
                result = {'id': row['id'], 'reference': row.get('text'), 'prediction': prediction, 'duration_seconds': row['duration_seconds'], 'seconds': seconds, 'tokens': tokens, 'text_tokens': sum(token < 50257 for token in tokens), 'hit_token_limit': len(tokens) >= config.max_new_tokens, 'decoder_layers': count, 'repeat': repeat}
                results.append(result)
                save(folder / (prefix + '_predictions.json'), results)
                print(args.split, count, repeat, index + 1, '/', len(rows), round(seconds, 3), prediction, flush=True)
        finally:
            done.set()
            thread.join()
        metadata['memory_sample_interval_seconds'] = 0.02
        metadata['sampled_memory_peak'] = {key: max(point[key] for point in samples) for key in samples[0]}
        metadata['memory_after_warmup'] = samples[0]
        metadata['memory_after_run'] = samples[-1]
        metadata['completed'] = True
        save(folder / (prefix + '_info.json'), metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--layers', choices=['all', '32', '30', '28', '24'], default='all')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--round', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'mps', 'cuda'], default='auto')
    parser.add_argument('--fixed', action='store_true')
    parser.add_argument('--fixed-only', action='store_true')
    args = parser.parse_args()
    assert args.repeats > 0 and args.limit >= 0
    assert args.round >= 0
    if args.fixed_only:
        assert args.split == 'validation' and args.limit == 0
    logging.set_verbosity_error()
    counts = LAYERS if args.layers == 'all' else [int(args.layers)]
    if args.prepare:
        for count in counts:
            prepare(count)
    elif args.round:
        assert len(counts) == 1
        measure(args, counts[0], args.round)
    else:
        for repeat in range(1, args.repeats + 1):
            order = counts[(repeat - 1) % len(counts):] + counts[:(repeat - 1) % len(counts)]
            for count in order:
                command = [sys.executable, 'run.py', '--split', args.split, '--layers', str(count), '--round', str(repeat), '--limit', str(args.limit), '--device', args.device]
                if args.fixed:
                    command.append('--fixed')
                if args.fixed_only:
                    command.append('--fixed-only')
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
