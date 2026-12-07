from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', choices=['training', 'quality', 'timing', 'extra', 'all'], default='all')
    args = parser.parse_args()
    commands = []
    names = []
    for layers in [28, 24]:
        for steps in [10, 50]:
            for mode in ['ce', 'kd']:
                names.append((layers, steps, mode, f'{mode}_{layers}_steps{steps}_lr0.0001'))
    names.append((24, 50, 'pure_kd', 'pure_kd_24_steps50_lr0.0001'))
    if args.part in ['training', 'all']:
        commands.append(['train.py', 'cache', '--steps', '50'])
        for layers, steps, mode, name in names:
            commands.append(['train.py', 'train', '--layers', str(layers), '--steps', str(steps), '--mode', mode])
    if args.part in ['quality', 'all']:
        for layers, steps, mode, name in names:
            commands.append(['train.py', 'eval', '--layers', str(layers), '--adapter', 'experiments/adapters/' + name])
        for layers in [32, 28, 24]:
            commands.append(['train.py', 'eval', '--layers', str(layers), '--split', 'extra-test'])
        for layers, name in [(28, 'ce_28_steps50_lr0.0001'), (24, 'kd_24_steps50_lr0.0001')]:
            commands.append(['train.py', 'eval', '--layers', str(layers), '--split', 'extra-test', '--adapter', 'experiments/adapters/' + name])
    if args.part in ['timing', 'all']:
        timing = json.loads((ROOT / 'experiments/config.json').read_text())['timing']
        for repeat, order in enumerate(timing['student24_order'], start=1):
            for layers in order:
                command = ['train.py', 'eval', '--layers', str(layers), '--split', 'extra-test', '--limit', str(timing['files']), '--repeat', str(repeat)]
                if layers == 24:
                    command.extend(['--adapter', 'experiments/adapters/kd_24_steps50_lr0.0001'])
                commands.append(command)
        for repeat, order in enumerate(timing['student28_order'], start=1):
            for variant in order:
                command = ['train.py', 'eval', '--layers', '32' if variant == 'base' else '28']
                if variant == 'trained28':
                    command.extend(['--adapter', 'experiments/adapters/ce_28_steps50_lr0.0001'])
                command.extend(['--split', 'extra-test', '--limit', str(timing['files']), '--repeat', str(repeat), '--timing-group', 'timing-final'])
                commands.append(command)
    if args.part in ['extra', 'all']:
        for variant in ['cpu_fp32', 'cpu_int8', 'mps_fp16', 'encoder28', 'both28']:
            commands.append(['extra.py', variant, '--limit', '8' if variant.startswith('cpu') else '64'])
    # повторяем те же запуски по очереди
    for index, command in enumerate(commands, start=1):
        print(index, '/', len(commands), ' '.join(command), flush=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
