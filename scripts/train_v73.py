#!/usr/bin/env python3
"""Fit and freeze the version 7.3 detector.

Reads the training list (default <work_dir>/train.tsv, written by ``ai-eve v73 lists``)
and the inputs computed by ``ai-eve v73 features``; writes model_v73.pkl, its sha256
and SUMMARY.txt into <work_dir>/model (or --out).

    python scripts/train_v73.py --config configs/v73.yaml [--list train.tsv] [--out DIR]
"""

from __future__ import annotations

import argparse
import sys

from ai_eve.cli import DEFAULT_CONFIG, clip_rows, default_list, log, run_train
from ai_eve.models.v73_config import load_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--list', help='default <work_dir>/train.tsv')
    p.add_argument('--out', help='model directory (default <work_dir>/model)')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    sha = run_train(cfg, clip_rows(default_list(cfg, args.list)), args.out, args.workers)
    log(f'model sha256 {sha}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
