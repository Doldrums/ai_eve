"""Training and scoring of version 7.3 from the configured inputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import v73
from .v73_config import expand
from .v73_inputs import BlurTable, LatentTable, ProbeFeatures, load_props
from .v73_lists import read_list


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def training_list(cfg, path=None):
    return read_list(Path(path) if path else expand(cfg.work_dir) / 'train.tsv')


def train(cfg, rows, out=None):
    """Fit and freeze the model on the rows whose inputs are complete; return its sha256."""
    probe = ProbeFeatures(cfg.inputs)
    latents = LatentTable(cfg.latents, cfg.gate)
    props = load_props(rows, expand(cfg.inputs.pose), expand(cfg.work_dir) / 'props.json')
    keep = v73.usable(rows, probe, latents, props)
    log(f'clips with complete inputs {len(keep)} of {len(rows)}; families {len(latents.families)}')
    table = v73.assemble(keep, probe, BlurTable(cfg.inputs), latents, props, cfg.model.resolutions)
    model, oof = v73.build(table, cfg.model, latents.families, cfg.version)
    out = Path(out) if out else expand(cfg.work_dir) / 'model'
    sha = v73.freeze(model, table, oof, out)
    print((out / 'SUMMARY.txt').read_text(encoding='utf-8'))
    return sha


def score(cfg, model_path, rows, out):
    """Scores and verdicts of the rows with probe features, written to ``out`` as JSON."""
    model, sha = v73.load_frozen(model_path)
    probe = ProbeFeatures(cfg.inputs)
    latents = LatentTable(cfg.latents, cfg.gate)
    if latents.families.tolist() != model['families']['mtv']:
        raise SystemExit('the configured latent families differ from those of the model')
    ready = [r[0] for r in rows if probe.has(r[0])]
    missing = [r[0] for r in rows if not probe.has(r[0])]
    blur, scores = BlurTable(cfg.inputs), np.zeros(0)
    if ready:
        scores = v73.score(model, np.stack([probe.get(k) for k in ready]),
                           np.array([blur.get(k) for k in ready], float),
                           np.array([latents.get(k) for k in ready], float))
    verdicts = v73.verdict(scores, model['T1'], model['T5'])
    result = dict(model_sha256=sha, T1=model['T1'], T5=model['T5'],
                  without_probe_features=missing,
                  scores={k: dict(score=float(s), verdict=v, latents=k in latents)
                          for k, s, v in zip(ready, scores, verdicts)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    counts = {v: verdicts.count(v) for v in ('AI (1 %)', 'AI (5 %)', 'not flagged')}
    log(f'scored {len(ready)} of {len(rows)} clips: {counts} -> {out}')
    return result
