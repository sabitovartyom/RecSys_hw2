"""CLI: python run.py --mode smoke | full [--refresh]."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / 'cache' / 'huggingface'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/recsys-matplotlib')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

from pipeline import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    run(args.mode, args.refresh)
