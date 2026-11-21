#!/usr/bin/env python3
import argparse
import sys

from ai_eve.cli import DEFAULT_CONFIG
from ai_eve.models.v73_config import load_config
from ai_eve.models.v73_run import log, train, training_list


def main(argv=None):
    p = argparse.ArgumentParser(description='Fit and freeze the version 7.3 detector.')
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='training configuration')
    p.add_argument('--list', help='training list (default: train.tsv in the work directory)')
    p.add_argument('--out', help='model directory (default: model in the work directory)')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    log(f'model sha256 {train(cfg, training_list(cfg, args.list), args.out)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
