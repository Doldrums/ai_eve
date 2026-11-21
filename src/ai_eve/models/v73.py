"""Version 7.3 detector: a DINOv3 and V-JEPA 2 probe fused with blur and MTVCrafter latent families."""

from __future__ import annotations

import datetime
import hashlib
import pickle
from dataclasses import dataclass

import numpy as np

from . import v73_fit as fit

BLOCKS = ('blur', 'lat_mtv')
OWN_SOURCES = ('our copy pairs', 'our AI (approved)', 'our live', 'our drivers', 'our trend corpus')


@dataclass
class Table:
    keys: list[str]
    y: np.ndarray
    groups: np.ndarray
    cells: np.ndarray
    matched: np.ndarray
    probe_x: np.ndarray
    blocks: list[np.ndarray]


def source_family(source):
    return 'our' if source in OWN_SOURCES else source


def usable(rows, probe, latents, props):
    return [r for r in rows if probe.has(r[0]) and r[0] in latents and r[0] in props]


def assemble(rows, probe, blur, latents, props, resolutions):
    keys = [r[0] for r in rows]
    y = np.array([int(r[2]) for r in rows])
    resolution = [fit.resolution_group(props[k]['W'], props[k]['H'], resolutions) for k in keys]
    torso = np.array([props[k]['torso_frac'] for k in keys], float)
    duration = np.array([props[k]['dur'] for k in keys], float)
    cells = fit.nuisance_cells([source_family(r[4]) for r in rows], resolution, torso, duration)
    blocks = [np.array([table.get(k) for k in keys], float) for table in (blur, latents)]
    return Table(keys, y, np.array([r[3] for r in rows]), cells, fit.matched_mask(cells, y),
                 np.stack([probe.get(k) for k in keys]), blocks)


def build(table, cfg, families, version):
    """The model fitted on every clip, with thresholds from its out-of-fold live scores."""
    oof = fit.cross_val_scores(table.probe_x, table.blocks, table.y, table.groups, table.cells, cfg)
    t1, t5 = fit.live_thresholds(oof, table.y, table.groups, cfg)
    probe, fusion, medians = fit.fit_final(table.probe_x, table.blocks, table.y, table.groups, table.cells, cfg)
    model = dict(version=version, blocks=list(BLOCKS), gens=['mtv'], families={'mtv': [int(f) for f in families]},
                 probe=probe, fusion=fusion, medians={n: m.tolist() for n, m in zip(BLOCKS, medians)},
                 T1=t1, T5=t5, probe_features='dv3vj', oof_scores={k: float(v) for k, v in zip(table.keys, oof)})
    return model, oof


def summary(model, table, oof, sha, name):
    every = fit.metrics(oof, table.y)
    matched = fit.metrics(oof, table.y, table.matched)
    live = table.y == 0
    return '\n'.join([
        f"Version {model['version']} (frozen {datetime.datetime.now():%Y-%m-%d %H:%M})",
        f'{name} sha256 {sha}',
        f"blocks: probe (DINOv3 + V-JEPA 2) + {', '.join(model['blocks'])}; families: {len(model['families']['mtv'])}",
        f'trained on {len(table.y)} clips (AI {int(table.y.sum())}), {len(set(table.groups.tolist()))} groups; '
        f'matched-cell clips {int(table.matched.sum())}',
        f"thresholds T1 {model['T1']:.3f}, T5 {model['T5']:.3f}",
        f'out-of-fold: AUC {every[0]:.3f}, {100 * every[1]:.0f} / {100 * every[2]:.0f} %; '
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
    """Write the model, its sha256 and SUMMARY.txt; return the sha256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (name + '.tmp')
    with open(tmp, 'wb') as handle:
        pickle.dump(model, handle)
    tmp.replace(out_dir / name)
    sha = sha256(out_dir / name)
    (out_dir / (name + '.sha256')).write_text(f'{sha}  {name}\n', encoding='utf-8')
    (out_dir / 'SUMMARY.txt').write_text(summary(model, table, oof, sha, name), encoding='utf-8')
    return sha


def load_frozen(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle), sha256(path)


def score(model, probe_x, blur, latents):
    medians = [model['medians'][name] for name in BLOCKS]
    return fit.score_clips(model['probe'], model['fusion'], medians, probe_x, [blur, latents])


def verdict(scores, t1, t5):
    return ['AI (1 %)' if s > t1 else 'AI (5 %)' if s > t5 else 'not flagged' for s in scores]
