from pathlib import Path
import csv
import json

import jiwer
import numpy as np

from table import normalize, quality, latency

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / 'experiments'


def load(path):
    return json.loads(path.read_text())


def memory_peaks(info):
    return {key.replace('_bytes', '_peak_mib'): value / 1024**2 for key, value in info.get('sampled_memory_peak', {}).items()}


def error_counts(rows):
    values = {}
    for row in rows:
        result = jiwer.process_words(normalize(row['reference']), normalize(row['prediction']))
        values[row['id']] = (result.substitutions + result.deletions + result.insertions, result.hits + result.substitutions + result.deletions)
    return values


def difference(rows, baseline):
    current = error_counts(rows)
    original = error_counts(baseline)
    assert current.keys() == original.keys()
    ids = sorted(current)
    errors = np.array([current[key][0] - original[key][0] for key in ids])
    words = np.array([original[key][1] for key in ids])
    assert all(current[key][1] == original[key][1] for key in ids)
    indices = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
    values = 100 * errors[indices].sum(axis=1) / words[indices].sum(axis=1)
    return {'wer_delta_pp': 100 * errors.sum() / words.sum(), 'wer_delta_ci_low_pp': float(np.percentile(values, 2.5)), 'wer_delta_ci_high_pp': float(np.percentile(values, 97.5))}


def balanced_timing():
    samples = {32: {}, 24: {}}
    rounds = []
    order = {}
    for path in sorted((FOLDER / 'timing').glob('*_summary.json')):
        info = load(path)
        rows = load(path.with_name(path.name.replace('_summary', '_predictions')))
        layers = info['decoder_layers']
        assert len(rows) == 16
        order[layers, info['repeat']] = [row['id'] for row in rows]
        rounds.append({'decoder_layers': layers, 'repeat': info['repeat'], **latency(rows), **memory_peaks(info)})
        for row in rows:
            samples[layers].setdefault(row['id'], []).append(row)
    if len(rounds) != 6:
        return
    assert samples[32].keys() == samples[24].keys()
    for repeat in [1, 2, 3]:
        assert order[32, repeat] == order[24, repeat]
    ids = sorted(samples[32])
    times = {}
    changed = {}
    for layers in [32, 24]:
        assert all(len(samples[layers][key]) == 3 for key in ids)
        times[layers] = np.array([np.median([row['seconds'] for row in samples[layers][key]]) for key in ids])
        changed[layers] = sum(len({row['prediction'] for row in samples[layers][key]}) > 1 for key in ids)
    indices = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
    ratios = times[32][indices].mean(axis=1) / times[24][indices].mean(axis=1)
    result = {'files': len(ids), 'repeats': 3, 'baseline_decoder_layers': 32, 'student_decoder_layers': 24, 'split': 'first 16 extra-test files; same subset every repeat', 'paired_mean_speedup': float(times[32].mean() / times[24].mean()), 'paired_speedup_ci_low': float(np.percentile(ratios, 2.5)), 'paired_speedup_ci_high': float(np.percentile(ratios, 97.5)), 'baseline_median_ms': float(np.median(times[32]) * 1000), 'student_median_ms': float(np.median(times[24]) * 1000), 'changed_predictions_between_repeats': changed, 'uncertainty': 'paired utterance bootstrap conditional on this small subset; system-level timing drift is not fully represented', 'rounds': rounds}
    result['round_speedups'] = [{'repeat': repeat, 'mean_latency_speedup': next(row['mean_ms'] for row in rounds if row['decoder_layers'] == 32 and row['repeat'] == repeat) / next(row['mean_ms'] for row in rounds if row['decoder_layers'] == 24 and row['repeat'] == repeat)} for repeat in [1, 2, 3]]
    fields = list(dict.fromkeys(key for row in rounds for key in row))
    with (FOLDER / 'timing.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rounds)


def final_timing():
    samples = {'base': {}, 'pruned28': {}, 'ce28': {}}
    grouped = {key: [] for key in samples}
    order = {}
    rounds = []
    for path in sorted((FOLDER / 'timing-final').glob('*_summary.json')):
        info = load(path)
        rows = load(path.with_name(path.name.replace('_summary', '_predictions')))
        variant = 'base' if info['decoder_layers'] == 32 else 'ce28' if info['lora_merged'] else 'pruned28'
        assert len(rows) == 16 and not any(row['hit_token_limit'] for row in rows)
        grouped[variant].extend(rows)
        order[variant, info['repeat']] = [row['id'] for row in rows]
        rounds.append({'variant': variant, 'repeat': info['repeat'], **latency(rows), **memory_peaks(info)})
        for row in rows:
            samples[variant].setdefault(row['id'], []).append(row)
    if len(rounds) != 9:
        return
    ids = sorted(samples['base'])
    for repeat in [1, 2, 3]:
        assert order['base', repeat] == order['pruned28', repeat] == order['ce28', repeat]
    times = {}
    for variant, values in samples.items():
        assert set(values) == set(ids) and all(len(values[key]) == 3 for key in ids)
        assert all(len({row['prediction'] for row in values[key]}) == 1 for key in ids)
        times[variant] = np.array([np.median([row['seconds'] for row in values[key]]) for key in ids])
    indices = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
    summary = []
    for variant in samples:
        ratio = times['base'][indices].mean(axis=1) / times[variant][indices].mean(axis=1)
        summary.append({'variant': variant, 'files': len(ids), 'repeats': 3, **latency(grouped[variant]), 'paired_speedup': float(times['base'].mean() / times[variant].mean()), 'ci_low': float(np.percentile(ratio, 2.5)), 'ci_high': float(np.percentile(ratio, 97.5))})
    with (FOLDER / 'final_timing.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    balanced_timing()
    final_timing()
    baselines = {}
    table = []
    trained = {}
    for layers in [32, 28, 24]:
        folder = ROOT / 'results/validation' / ('layers_' + str(layers))
        rows = load(folder / 'round_1_predictions.json')
        info = load(folder / 'round_1_info.json')
        baselines[layers] = rows
        table.append({'group': 'validation64_mps', 'variant': 'pruned_' + str(layers), 'encoder_layers': 32, 'decoder_layers': layers, 'files': len(rows), 'steps': 0, 'loss': '', 'learning_rate': '', 'timing_group': 'original validation run', 'base_weight_file_mib': info['weight_bytes'] / 1024**2, 'weight_tensor_storage_mib': info['parameters'] * 2 / 1024**2, **memory_peaks(info), **quality(rows), **latency(rows)})
    for path in sorted((FOLDER / 'validation').glob('*_summary.json')):
        info = load(path)
        rows = load(path.with_name(path.name.replace('_summary', '_predictions')))
        name = info['name']
        run = FOLDER / 'runs' / (name + '_info.json')
        training = load(run) if run.exists() else {}
        if training and len(rows) == 64:
            trained[training['decoder_layers'], training['steps'], training['learning_rate'], training['mode']] = rows
        layers = info['decoder_layers']
        ids = {row['id'] for row in rows}
        baseline = [row for row in baselines[layers] if row['id'] in ids]
        teacher = [row for row in baselines[32] if row['id'] in ids]
        delta = difference(rows, baseline)
        base_info = load(ROOT / 'results/validation' / ('layers_' + str(layers)) / 'round_1_info.json')
        table.append({'group': 'validation64_mps' if len(rows) == 64 else 'validation_pilot_mps', 'variant': name, 'encoder_layers': 32, 'decoder_layers': layers, 'files': len(rows), 'steps': training.get('steps', ''), 'loss': training.get('mode', ''), 'learning_rate': training.get('learning_rate', ''), 'timing_group': 'exploratory sequential single pass', 'weight_tensor_storage_mib': info.get('parameter_bytes', base_info['parameters'] * 2) / 1024**2, **memory_peaks(info), **quality(rows), **latency(rows), **delta, 'wer_teacher_delta_pp': quality(rows)['wer_pct'] - quality(teacher)['wer_pct']})
    for path in sorted((FOLDER / 'extra').glob('*_info.json')):
        info = load(path)
        if not info.get('completed'):
            continue
        rows = load(path.with_name(path.name.replace('_info', '_predictions')))
        count = len(rows)
        device = info['device']
        table.append({'group': f'validation_first{count}_{device}', 'variant': info['variant'], 'encoder_layers': info['encoder_layers'], 'decoder_layers': info['decoder_layers'], 'files': count, 'steps': 0, 'loss': '', 'learning_rate': '', 'timing_group': 'exploratory sequential single pass', 'weight_tensor_storage_mib': info['weight_tensor_storage_bytes'] / 1024**2, **memory_peaks(info), **quality(rows), **latency(rows)})
        if device == 'mps':
            ids = {row['id'] for row in rows}
            for layers in [32, 28, 24]:
                original = [row for row in baselines[layers] if row['id'] in ids]
                variant = 'pruned_' + str(layers) + '_matched'
                if not any(row['group'] == f'validation_first{count}_mps' and row['variant'] == variant for row in table):
                    table.append({'group': f'validation_first{count}_mps', 'variant': variant, 'encoder_layers': 32, 'decoder_layers': layers, 'files': count, 'steps': 0, 'loss': '', 'learning_rate': '', 'timing_group': 'historical timing omitted; quality only', **quality(original)})
    holdout = {}
    holdout_layers = {}
    for path in sorted((FOLDER / 'extra-test').glob('*_summary.json')):
        info = load(path)
        rows = load(path.with_name(path.name.replace('_summary', '_predictions')))
        scored = [row for row in rows if row['reference'] is not None]
        holdout[info['name']] = scored
        holdout_layers[info['name']] = info['decoder_layers']
        run = FOLDER / 'runs' / (info['name'] + '_info.json')
        training = load(run) if run.exists() else {}
        table.append({'group': 'extra_test128_mps', 'variant': info['name'], 'encoder_layers': 32, 'decoder_layers': info['decoder_layers'], 'files': len(rows), 'quality_files': len(scored), 'steps': training.get('steps', 0), 'loss': training.get('mode', ''), 'learning_rate': training.get('learning_rate', ''), 'timing_group': 'exploratory sequential single pass', 'weight_tensor_storage_mib': info['parameter_bytes'] / 1024**2, **memory_peaks(info), **quality(scored), **latency(rows)})
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (FOLDER / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    training_table = []
    for path in sorted((FOLDER / 'runs').glob('*_info.json')):
        info = load(path)
        if not info.get('completed'):
            continue
        losses = load(path.with_name(path.name.replace('_info', '_loss')))
        before = np.mean(info['probe_before'], axis=0)
        after = np.mean(info['probe_after'], axis=0)
        training_table.append({'variant': info['name'], 'decoder_layers': info['decoder_layers'], 'mode': info['mode'], 'steps': info['steps'], 'files': len(info['sample_ids']), 'learning_rate': info['learning_rate'], 'trainable_parameters': info['trainable_parameters'], 'probe_ce_before': before[0], 'probe_ce_after': after[0], 'probe_kd_before': before[1], 'probe_kd_after': after[1], 'training_seconds': info['training_seconds'], 'adapter_mib': info['adapter_bytes'] / 1024**2, 'largest_step_mps_live_mib': max(row['mps_live_bytes'] for row in losses) / 1024**2})
    if training_table:
        with (FOLDER / 'training.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(training_table[0]))
            writer.writeheader()
            writer.writerows(training_table)
    print('group | variant | files | WER | median ms')
    for row in table:
        print(row['group'], row['variant'], row['files'], round(row['wer_pct'], 2), round(row['median_ms']) if 'median_ms' in row else '-', sep=' | ')


if __name__ == '__main__':
    main()
