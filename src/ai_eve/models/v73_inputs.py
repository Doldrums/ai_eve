"""Readers of the per-clip inputs of version 7.3."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..latents.families import family_gate
from .v73_config import expand

DINOV3_ROWS = [1, 2]
BLUR_NAMES = ('ew_hi', 'blur_hilo_ew', 'blur_slope_ew')


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'{path.name}.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(value), encoding='utf-8')
    tmp.replace(path)


class ProbeFeatures:
    """DINOv3 blocks 12 and 16 followed by the V-JEPA 2 layers, as one float32 vector."""

    def __init__(self, inputs):
        self.dinov3 = expand(inputs.dinov3)
        self.vjepa = expand(inputs.vjepa)

    def has(self, key):
        return (self.dinov3 / f'{key}.npy').exists() and (self.vjepa / f'{key}.npy').exists()

    def get(self, key):
        dinov3 = np.load(self.dinov3 / f'{key}.npy').astype(np.float32)[DINOV3_ROWS].ravel()
        return np.r_[dinov3, np.load(self.vjepa / f'{key}.npy').astype(np.float32).ravel()]


class BlurTable:

    def __init__(self, inputs):
        self.directory = expand(inputs.blur)

    def get(self, key):
        path = self.directory / f'{key}.json'
        if not path.exists():
            return [np.nan] * len(BLUR_NAMES)
        record = read_json(path)
        return [np.nan if record.get(n) is None else record[n] for n in BLUR_NAMES]


def gate_mask(bank, gate):
    return family_gate(bank['mgen_shift'], bank['mgen_up'], bank['mgen_q'], bank['mvae_q'],
                       bank['fire_copy'], gate)


class LatentTable:
    """Motion-matched features of the gated families: bank clips, then clips with token features."""

    def __init__(self, latents, gate):
        bank = np.load(expand(latents.bank), allow_pickle=True)
        self.families = np.where(gate_mask(bank, gate))[0]
        self.values = {str(k): row[self.families] for k, row in zip(bank['key'], bank['feat_mot'])}
        extra = expand(latents.token_features)
        if extra.exists():
            tokens = np.load(extra)
            for name, row in zip(tokens['key'], tokens['feat_mot']):
                self.values[str(name).split('__', 1)[1]] = row[self.families]

    def __contains__(self, key):
        return key in self.values

    def get(self, key):
        return self.values.get(key, np.full(len(self.families), np.nan))


def torso_fraction(kp, height, min_conf=0.3, min_frames=5):
    """Median shoulder-to-hip distance over frames where all four joints are seen, over frame height."""
    ok = (kp[:, [5, 6, 11, 12], 2] > min_conf).all(1)
    if ok.sum() < min_frames:
        return np.nan
    shoulders = kp[ok][:, [5, 6], :2].mean(1)
    hips = kp[ok][:, [11, 12], :2].mean(1)
    return float(np.median(np.linalg.norm(shoulders - hips, axis=1)) / height)


def clip_props(job):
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


def load_props(rows, pose_dir, cache, workers=16):
    """Resolution, duration and person size of every clip, computed once and cached."""
    props = read_json(cache) if cache.exists() else {}
    todo = [(r[0], r[1], str(Path(pose_dir) / f'{r[0]}.npz')) for r in rows if r[0] not in props]
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            props.update(pool.map(clip_props, todo, chunksize=16))
        write_json(cache, props)
    return props
