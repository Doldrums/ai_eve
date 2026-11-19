#!/usr/bin/env python3
"""Score a clip list with a frozen version 7.3 model.

Missing inputs of the clips are computed first (as ``ai-eve v73 features``; skip with
--no-features). Writes {key: score, verdict} with the model's sha256 and thresholds
to <work_dir>/scores_<list name>.json (or --out). A verdict is 'AI (1 %)' above T1,
'AI (5 %)' above T5, else 'not flagged'.

    python scripts/score_v73.py --model model_v73.pkl --list clips.tsv [--sha PREFIX] [--out scores.json]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ai_eve.cli import DEFAULT_CONFIG, add_score_options, clip_rows, run_features, run_score, work_dir
from ai_eve.models.v73_config import load_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    add_score_options(p)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    rows = clip_rows(args.list)
    if not args.no_features:
        run_features(cfg, rows, args.stages, args.device, args.workers)
    out = args.out or work_dir(cfg) / f'scores_{Path(args.list).stem}.json'
    run_score(cfg, args.model, rows, out, args.sha)
    return 0


if __name__ == '__main__':
    sys.exit(main())
