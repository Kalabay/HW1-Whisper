from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    for script in ['scripts/prepare_assets.py', 'scripts/prepare_golos.py']:
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    subprocess.run([sys.executable, 'run.py', '--prepare'], cwd=ROOT, check=True)
    print('models and data ready')


if __name__ == '__main__':
    main()
