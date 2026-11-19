"""Thin readers of the cached per-clip inputs of version 7.3.

Probe features (DINOv3, V-JEPA 2), blur statistics, VAE rhythm, latent-family
features and clip properties are read from caches; clip properties missing from
the caches are computed from the video header and the pose track and stored in
the work directory.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..latents.families import family_gate
from .v73_config import expand

BLUR_NAMES = ('ew_hi', 'blur_hilo_ew', 'blur_slope_ew')


def _json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


class ProbeFeatures:
    """DINOv3 rows (default blocks 12 and 16) followed by the V-JEPA 2 layers, float32."""

    def __init__(self, inputs):
        self.dv3 = expand(inputs.dinov3_dir)
        self.vj = expand(inputs.vjepa_dir)
        self.rows = list(inputs.dinov3_rows)

    def has(self, key):
        return (self.dv3 / f'{key}.npy').exists() and (self.vj / f'{key}.npy').exists()

    def get(self, key):
        dv3 = np.load(self.dv3 / f'{key}.npy').astype(np.float32)[self.rows].ravel()
        vj = np.load(self.vj / f'{key}.npy').astype(np.float32).ravel()
        return np.r_[dv3, vj]


def _nan(values):
    return [np.nan if v is None else v for v in values]


class BlurTable:
    """Frozen v7 blur values first, then the first measurement directory holding the clip."""

    def __init__(self, inputs):
        frozen = expand(inputs.blur_frozen)
        self.frozen = _json(frozen) if frozen.exists() else {}
        root = expand(inputs.blur_meas_root)
        names = sorted(os.listdir(root)) if root.is_dir() else []
        self.dirs = [root / d for d in names if d.startswith(inputs.blur_meas_prefix)]

    def get(self, key):
        if key in self.frozen:
            return _nan(self.frozen[key][1:4])
        for directory in self.dirs:
            path = directory / f'{key}.json'
            if path.exists():
                return _nan([_json(path).get(n) for n in BLUR_NAMES])
        return [np.nan] * 3


class RhythmTable:
    """VAE rhythm of the frozen v7 measurements (columns 4..6); used by version 7.2 only."""

    def __init__(self, inputs):
        path = expand(inputs.rhythm_frozen)
        self.frozen = _json(path) if path.exists() else {}

    def get(self, key):
        return _nan(self.frozen[key][4:7]) if key in self.frozen else [np.nan] * 3


def gate_mask(bank, gate):
    """Families of a clipfeat bank kept by the paired driver -> copy gate."""
    return family_gate(bank['mgen_shift'], bank['mgen_up'], bank['mgen_q'], bank['mvae_q'],
                       bank['fire_copy'], gate)


class LatentTable:
    """Motion-matched family features of the gated families, keyed by clip key.

    Bank clips come first (later kinds overwrite earlier ones, as in the bank's
    sorted file order), then each external file in order; external keys are
    ``<kind>__<key>``.
    """

    def __init__(self, latents, gate):
        bank = np.load(expand(latents.families), allow_pickle=True)
        self.families = np.where(gate_mask(bank, gate))[0]
        self.values = {}
        kinds = bank['kind'] if 'kind' in bank.files else [None] * len(bank['key'])
        for kind, key, row in zip(kinds, bank['key'], bank['feat_mot']):
            if latents.kinds is None or str(kind) in latents.kinds:
                self.values[str(key)] = row[self.families]
        for template in latents.ext:
            path = expand(template)
            if path.exists():
                ext = np.load(path)
                for key, row in zip(ext['key'], ext['feat_mot']):
                    self.values[str(key).split('__', 1)[1]] = row[self.families]

    def __contains__(self, key):
        return key in self.values

    def get(self, key):
        if key in self.values:
            return self.values[key]
        return np.full(len(self.families), np.nan)


def clip_props(job):
    """(key, video path, pose npz) -> (key, {W, H, dur, torso_frac})."""
    import cv2

    key, path, pose = job
    capture = cv2.VideoCapture(str(path))
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS) or 30
    capture.release()
    torso = np.nan
    if os.path.exists(pose):
        track = np.load(pose)
        torso = torso_fraction(track['kp'], float(track['H']))
    return key, dict(W=width, H=height, dur=frames / fps if frames > 0 else np.nan, torso_frac=torso)


def torso_fraction(kp, height, min_conf=0.3, min_frames=5):
    """Median shoulder-to-hip distance over frames with all four points, / frame height."""
    ok = (kp[:, [5, 6, 11, 12], 2] > min_conf).all(1)
    if ok.sum() < min_frames:
        return np.nan
    shoulders = kp[ok][:, [5, 6], :2].mean(1)
    hips = kp[ok][:, [11, 12], :2].mean(1)
    return float(np.median(np.linalg.norm(shoulders - hips, axis=1)) / height)


def load_props(rows, inputs, cache, workers=16):
    """Clip properties of ``rows``: seed files, then the cache, then computed and cached."""
    props = {}
    for template in inputs.props_seed:
        props.update(_json(expand(template)))
    if cache.exists():
        props.update(_json(cache))
    todo = [(r[0], r[1], str(expand(inputs.pose_dir) / f'{r[0]}.npz'))
            for r in rows if r[0] not in props]
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            fresh = dict(pool.map(clip_props, todo, chunksize=16))
        stored = _json(cache) if cache.exists() else {}
        stored.update(fresh)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(cache) + '.tmp')
        tmp.write_text(json.dumps(stored), encoding='utf-8')
        tmp.replace(cache)
        props.update(fresh)
    return props
