"""Version 7.3 detector: DINOv3 + V-JEPA 2 probe, blur and MTVCrafter latent families,
fused by a nuisance-balanced logistic regression.

:func:`assemble` turns a clip list and input lookups into arrays, :func:`build`
fits the frozen model (pure), :func:`freeze` writes it with its sha256 and a short
summary, :func:`score` applies a frozen model to new clips.
"""

from __future__ import annotations

import datetime
import hashlib
import pickle
from dataclasses import dataclass

import numpy as np

from . import v73_fit as fit

OUR_SOURCES = ('our copy pairs', 'our AI (approved)', 'our live', 'our drivers', 'our trend corpus')


def source_family(source):
    """'our' for every source of our own clips, the source name otherwise."""
    return 'our' if source in OUR_SOURCES else source


@dataclass
class Table:
    keys: list[str]
    y: np.ndarray
    groups: np.ndarray
    sources: np.ndarray
    cells: np.ndarray
    matched: np.ndarray
    probe_x: np.ndarray
    blocks: dict[str, np.ndarray]


def usable(rows, probe, latents, props):
    """Rows whose probe features, latent features and properties all exist."""
    return [r for r in rows if probe.has(r[0]) and r[0] in latents and r[0] in props]


def assemble(rows, probe, block_tables, props, resolutions):
    """Arrays of the clips in ``rows`` (order kept). ``block_tables``: name -> object with get(key)."""
    keys = [r[0] for r in rows]
    y = np.array([int(r[2]) for r in rows])
    groups = np.array([r[3] for r in rows])
    sources = np.array([r[4] for r in rows])
    resolution = np.array([fit.resolution_group(props[k]['W'], props[k]['H'], resolutions) for k in keys])
    torso = np.array([props[k].get('torso_frac', np.nan) for k in keys], float)
    duration = np.array([props[k].get('dur', np.nan) for k in keys], float)
    cells = fit.nuisance_cells([source_family(s) for s in sources], resolution, torso, duration)
    blocks = {name: np.array([table.get(k) for k in keys], float) for name, table in block_tables.items()}
    probe_x = np.stack([probe.get(k) for k in keys])
    return Table(keys, y, groups, sources, cells, fit.matched_mask(cells, y), probe_x, blocks)


def recipe_of(model_cfg):
    return fit.Recipe(probe_c=model_cfg.probe_c, fusion_c=model_cfg.fusion_c,
                      max_iter=model_cfg.max_iter, outer_folds=model_cfg.outer_folds,
                      inner_folds=model_cfg.inner_folds, seed=model_cfg.seed,
                      impute=model_cfg.impute)


def build(table, model_cfg, families, version='7.3'):
    """Out-of-fold scores, thresholds and the model fitted on every clip (pure)."""
    recipe = recipe_of(model_cfg)
    names = list(model_cfg.blocks)
    blocks = [table.blocks[n] for n in names]
    oof = fit.cross_val_scores(table.probe_x, blocks, table.y, table.groups, table.cells, recipe)
    t1, t5 = fit.live_thresholds(oof, table.y, table.groups, model_cfg.bootstrap_rounds,
                                 model_cfg.bootstrap_seed, model_cfg.bootstrap_percentile)
    probe, fusion, medians = fit.fit_final(table.probe_x, blocks, table.y, table.groups,
                                           table.cells, recipe)
    gens = [n[4:] for n in names if n.startswith('lat_')]
    model = dict(version=version, blocks=names, gens=gens,
                 families={g: list(map(int, families[g])) for g in gens},
                 probe=probe, fusion=fusion,
                 medians={n: np.asarray(m).tolist() for n, m in zip(names, medians)},
                 T1=t1, T5=t5, probe_features='dv3vj',
                 oof_scores={k: float(v) for k, v in zip(table.keys, oof)})
    return model, oof


def summary(model, table, oof, sha, name, frozen_at=None):
    """Short text summary of a frozen model and its out-of-fold quality."""
    frozen_at = frozen_at or datetime.datetime.now()
    every = fit.metrics(oof, table.y)
    matched = fit.metrics(oof, table.y, table.matched)
    live = table.y == 0
    fam = ', '.join(f'{g} {len(v)}' for g, v in model['families'].items())
    return '\n'.join([
        f"Version {model['version']} (frozen {frozen_at:%Y-%m-%d %H:%M})",
        f'{name} sha256 {sha}',
        f"blocks: probe (DINOv3 + V-JEPA 2) + {', '.join(model['blocks'])}; families: {fam}",
        f'trained on {len(table.y)} clips (AI {int(table.y.sum())}), '
        f'{len(set(table.groups.tolist()))} groups; matched-cell clips {int(table.matched.sum())}',
        f"thresholds T1 {model['T1']:.3f}, T5 {model['T5']:.3f}",
        f'out-of-fold (exploratory): AUC {every[0]:.3f}, {100 * every[1]:.0f} / {100 * every[2]:.0f} %; '
        f'matched AUC {matched[0]:.3f}, {100 * matched[1]:.0f} / {100 * matched[2]:.0f} %',
        f"out-of-fold live above T1 {100 * (oof[live] > model['T1']).mean():.1f} %, "
        f"above T5 {100 * (oof[live] > model['T5']).mean():.1f} %",
        '',
    ])


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(model, table, oof, out_dir, name='model_v73.pkl'):
    """Write the pickle, its sha256 and SUMMARY.txt into ``out_dir``; return the sha."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    tmp = out_dir / (name + '.tmp')
    with open(tmp, 'wb') as handle:
        pickle.dump(model, handle)
    tmp.replace(path)
    sha = sha256(path)
    (out_dir / (name + '.sha256')).write_text(f'{sha}  {name}\n', encoding='utf-8')
    (out_dir / 'SUMMARY.txt').write_text(summary(model, table, oof, sha, name), encoding='utf-8')
    return sha


def load_frozen(path, expected_sha=None):
    """Load a frozen model; refuse it when its sha256 does not start with ``expected_sha``."""
    sha = sha256(path)
    if expected_sha and not sha.startswith(expected_sha):
        raise ValueError(f'{path}: sha256 {sha[:12]} does not match {expected_sha}')
    with open(path, 'rb') as handle:
        return pickle.load(handle), sha


def score(model, probe_x, block_values):
    """Scores of clips given probe features and ``{block: [n, d]}`` values (NaN = missing)."""
    blocks = [block_values[name] for name in model['blocks']]
    medians = [model['medians'][name] for name in model['blocks']]
    return fit.score_clips(model['probe'], model['fusion'], medians, probe_x, blocks)


def verdict(scores, t1, t5):
    """'AI (1 %)', 'AI (5 %)' or 'not flagged' per score."""
    return ['AI (1 %)' if s > t1 else 'AI (5 %)' if s > t5 else 'not flagged' for s in scores]
