from pathlib import Path
import argparse
import copy
import json
import random
import threading
import time

import psutil
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils import logging

from run import MODEL, ROOT, features, generate, load, read, save, sync
from table import quality, latency

EXPERIMENTS = ROOT / 'experiments'


def training_rows(count):
    rows = read('train')
    # перемешиваем записи чтобы порядок был одинаковым
    random.Random(42).shuffle(rows)
    return rows[:count]


def cache_teacher(count):
    rows = training_rows(count)
    folder = EXPERIMENTS / 'cache'
    folder.mkdir(parents=True, exist_ok=True)
    processor = WhisperProcessor.from_pretrained(MODEL, local_files_only=True, language='russian', task='transcribe')
    teacher = load(32).to('mps')
    information = []
    # заранее считаем подсказки учителя
    with torch.inference_mode():
        for index, row in enumerate(rows):
            path = folder / (row['id'] + '.pt')
            if not path.exists():
                values, mask = features(processor, row)
                full_ids = processor.tokenizer(row['text']).input_ids
                assert full_ids[0] == teacher.config.decoder_start_token_id
                decoder_ids = torch.tensor([full_ids[:-1]], device='mps')
                labels = torch.tensor([full_ids[1:]], dtype=torch.long)
                labels[:, :3] = -100
                sync('mps')
                start = time.perf_counter()
                encoded = teacher.model.encoder(values.to('mps', dtype=torch.float16)).last_hidden_state
                logits = teacher(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), decoder_input_ids=decoder_ids, use_cache=False).logits
                sync('mps')
                sample = {'id': row['id'], 'text': row['text'], 'encoder': encoded.cpu(), 'decoder_ids': decoder_ids.cpu(), 'labels': labels, 'teacher_logits': logits.cpu(), 'teacher_seconds': time.perf_counter() - start, 'audio_sha256': row['sha256']}
                assert sample['teacher_logits'].shape[1] == labels.shape[1]
                torch.save(sample, path)
            information.append({'id': row['id'], 'file': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size, 'audio_sha256': row['sha256']})
            print('teacher cache', index + 1, '/', len(rows), row['id'], flush=True)
    save(EXPERIMENTS / 'teacher_cache.json', {'teacher_layers': 32, 'encoder_layers': 32, 'samples': information, 'teacher_frozen': True})


def forward_loss(model, sample, temperature):
    encoded = sample['encoder'].to('mps')
    ids = sample['decoder_ids'].to('mps')
    labels = sample['labels'].to('mps')
    logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), decoder_input_ids=ids, use_cache=False).logits.float()
    target = sample['teacher_logits'].to('mps').float()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    values = F.kl_div(F.log_softmax(logits / temperature, dim=-1), F.softmax(target / temperature, dim=-1), reduction='none').sum(-1)
    mask = labels != -100
    kd = values[mask].mean() * temperature**2
    return ce, kd


def train(args):
    assert args.layers in [28, 24]
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = load(args.layers)
    model.config._name_or_path = 'models/whisper-decoder-' + str(args.layers)
    targets = [name for name, module in model.named_modules() if name.startswith('model.decoder.layers.') and name.endswith(('.q_proj', '.v_proj'))]
    assert len(targets) == args.layers * 4
    # тут добавляем лору
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=targets, bias='none')
    # меняем только лору остальные веса не трогаем
    model = get_peft_model(model, config).to('mps')
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert parameters and all(parameter.dtype == torch.float32 for parameter in parameters)
    assert all('lora_' in name for name, parameter in model.named_parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
    rows = training_rows(args.steps * args.accumulation)
    assert len(rows) == args.steps * args.accumulation
    name = f'{args.mode}_{args.layers}_steps{args.steps}_lr{args.lr:g}'
    folder = EXPERIMENTS / 'adapters' / name
    info = {'name': name, 'mode': args.mode, 'decoder_layers': args.layers, 'steps': args.steps, 'accumulation': args.accumulation, 'learning_rate': args.lr, 'temperature': args.temperature, 'kd_weight': 0.0 if args.mode == 'ce' else 1.0 if args.mode == 'pure_kd' else 0.5, 'lora_rank': 8, 'lora_alpha': 16, 'lora_dropout': 0, 'trainable_parameters': sum(parameter.numel() for parameter in parameters), 'target_modules': targets, 'sample_ids': [row['id'] for row in rows], 'seed': 42, 'completed': False}
    save(EXPERIMENTS / 'runs' / (name + '_info.json'), info)
    probe = [torch.load(EXPERIMENTS / 'cache' / (row['id'] + '.pt'), weights_only=True) for row in rows[:4]]
    with torch.no_grad():
        before = [tuple(float(value.detach().cpu()) for value in forward_loss(model, sample, args.temperature)) for sample in probe]
    log = []
    started = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        ce_values = []
        kd_values = []
        sync('mps')
        start = time.perf_counter()
        # собираем градиент по нескольким записям
        for row in rows[step * args.accumulation:(step + 1) * args.accumulation]:
            sample = torch.load(EXPERIMENTS / 'cache' / (row['id'] + '.pt'), weights_only=True)
            ce, kd = forward_loss(model, sample, args.temperature)
            weight = info['kd_weight']
            # здесь учимся по текстам и подсказкам учителя
            loss = (1 - weight) * ce + weight * kd
            assert torch.isfinite(loss), 'nonfinite loss'
            (loss * (128 / args.accumulation)).backward()
            ce_values.append(float(ce.detach().cpu()))
            kd_values.append(float(kd.detach().cpu()))
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(128)
                assert torch.isfinite(parameter.grad).all(), 'nonfinite gradient'
        # обрезаем слишком большие градиенты
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        sync('mps')
        point = {'step': step + 1, 'ce': sum(ce_values) / len(ce_values), 'kd': sum(kd_values) / len(kd_values), 'gradient_norm': float(norm.cpu()), 'seconds': time.perf_counter() - start, 'mps_live_bytes': torch.mps.current_allocated_memory(), 'mps_driver_bytes': torch.mps.driver_allocated_memory()}
        log.append(point)
        save(EXPERIMENTS / 'runs' / (name + '_loss.json'), log)
        print(name, point, flush=True)
    with torch.no_grad():
        after = [tuple(float(value.detach().cpu()) for value in forward_loss(model, sample, args.temperature)) for sample in probe]
    model.save_pretrained(folder, safe_serialization=True)
    adapter = folder / 'adapter_config.json'
    data = json.loads(adapter.read_text())
    data['base_model_name_or_path'] = 'models/whisper-decoder-' + str(args.layers)
    adapter.write_text(json.dumps(data, indent=2) + '\n')
    card = folder / 'README.md'
    if card.exists():
        card.write_text(card.read_text().replace(str(ROOT) + '/', ''))
    info.update(completed=True, training_seconds=time.perf_counter() - started, probe_before=before, probe_after=after, nonzero_lora_b=sum(torch.count_nonzero(parameter).item() for name, parameter in model.named_parameters() if 'lora_B' in name), adapter_bytes=sum(path.stat().st_size for path in folder.glob('*.safetensors')))
    assert info['nonzero_lora_b'] > 0
    save(EXPERIMENTS / 'runs' / (name + '_info.json'), info)
    print('training complete', name, flush=True)


def evaluate(args):
    model = load(args.layers)
    if args.adapter:
        # перед проверкой сливаем лору с моделью
        model = PeftModel.from_pretrained(model, ROOT / args.adapter, is_trainable=False).merge_and_unload(safe_merge=True)
        assert not any('lora_' in name for name, value in model.named_parameters())
    model = model.to('mps').eval().requires_grad_(False)
    processor = WhisperProcessor.from_pretrained(MODEL, local_files_only=True, language='russian', task='transcribe')
    config = copy.deepcopy(model.generation_config)
    for key, value in {'language': 'russian', 'task': 'transcribe', 'forced_decoder_ids': None, 'do_sample': False, 'num_beams': 1, 'max_new_tokens': 128, 'max_length': 20, 'return_timestamps': False, 'use_cache': True, 'condition_on_prev_tokens': False}.items():
        setattr(config, key, value)
    name = Path(args.adapter).name if args.adapter else 'pruned_' + str(args.layers)
    if args.limit:
        name += '_pilot' + str(args.limit)
    rows = read(args.split)[:args.limit] if args.limit else read(args.split)
    destination = EXPERIMENTS / args.split
    if args.repeat:
        random.Random(42 + args.repeat).shuffle(rows)
        name += '_repeat' + str(args.repeat)
        destination = EXPERIMENTS / args.timing_group
    predictions = []
    done = threading.Event()
    memory = []
    def monitor():
        process = psutil.Process()
        while not done.is_set():
            memory.append({'rss_bytes': process.memory_info().rss, 'mps_live_bytes': torch.mps.current_allocated_memory(), 'mps_driver_bytes': torch.mps.driver_allocated_memory()})
            done.wait(0.02)
    with torch.inference_mode():
        for row in read('train')[:2]:
            generate(model, processor, features(processor, row), config, 'mps')
        thread = threading.Thread(target=monitor)
        thread.start()
        try:
            for index, row in enumerate(rows):
                prediction, tokens, seconds = generate(model, processor, features(processor, row), config, 'mps')
                predictions.append({'id': row['id'], 'reference': row['text'], 'prediction': prediction, 'duration_seconds': row['duration_seconds'], 'seconds': seconds, 'tokens': tokens, 'text_tokens': sum(token < 50257 for token in tokens), 'hit_token_limit': len(tokens) >= 128})
                save(destination / (name + '_predictions.json'), predictions)
                print(args.split, name, index + 1, '/', len(rows), prediction, flush=True)
        finally:
            done.set()
            thread.join()
    peaks = {key: max(row[key] for row in memory) for key in memory[0]}
    scored = [row for row in predictions if row['reference'] is not None]
    scores = quality(scored) if scored else quality(predictions)
    save(destination / (name + '_summary.json'), {'name': name, 'split': args.split, 'repeat': args.repeat, 'order_seed': 42 + args.repeat if args.repeat else None, 'decoder_layers': args.layers, 'files': len(rows), 'quality_files': len(scored), 'unlabeled_files': len(predictions) - len(scored), 'lora_merged': bool(args.adapter), 'parameters': sum(value.numel() for value in model.parameters()), 'parameter_bytes': sum(value.numel() * value.element_size() for value in model.parameters()), 'device': 'mps', 'dtype': 'float16', 'timing_protocol': 'matched subset, shuffled file order; see timing schedule for model order' if args.repeat else 'exploratory single pass after two training-file warmups; no balanced model order', 'memory_sample_interval_seconds': 0.02, 'sampled_memory_peak': peaks, **scores, **latency(predictions)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['cache', 'train', 'eval'])
    parser.add_argument('--layers', type=int, choices=[32, 28, 24], default=28)
    parser.add_argument('--mode', choices=['ce', 'kd', 'pure_kd'], default='kd')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--temperature', type=float, default=2)
    parser.add_argument('--adapter')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--split', choices=['validation', 'extra-test'], default='validation')
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--timing-group', choices=['timing', 'timing-final'], default='timing')
    args = parser.parse_args()
    assert args.steps > 0 and args.accumulation > 0 and args.lr > 0 and args.temperature > 0
    logging.set_verbosity_error()
    torch.set_num_threads(4)
    if args.stage == 'cache':
        cache_teacher(args.steps * args.accumulation)
    elif args.stage == 'train':
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
