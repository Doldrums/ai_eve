#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

from ai_eve.cli import DEFAULT_CONFIG
from ai_eve.models.v73_config import expand, load_config
from ai_eve.models.v73_features import compute
from ai_eve.models.v73_lists import read_list
from ai_eve.models.v73_run import score


def main(argv=None):
    p = argparse.ArgumentParser(description='Score a clip list with a frozen version 7.3 model.')
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='training configuration')
    p.add_argument('--model', required=True, help='frozen model_v73.pkl')
    p.add_argument('--list', required=True, help='clip list: key <tab> video path')
    p.add_argument('--out', help='scores JSON (default: scores_<list name>.json in the work directory)')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    rows = read_list(args.list)
    compute(rows, cfg)
    out = Path(args.out) if args.out else expand(cfg.work_dir) / f'scores_{Path(args.list).stem}.json'
    score(cfg, Path(args.model), rows, out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
