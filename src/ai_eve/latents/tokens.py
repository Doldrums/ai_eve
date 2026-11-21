"""Token files of a generator: which tokens of a clip are kept, and how they are stored."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .families import KINDS


def key_seed(key):
    return int(hashlib.md5(key.encode()).hexdigest()[:6], 16)


def latent_frame_motion(gray):
    """Mean absolute frame difference over the video frames each latent frame of a 4x temporal VAE covers."""
    gray = np.asarray(gray, np.float32)
    n_latent = (len(gray) - 1) // 4 + 1
    first = np.abs(np.diff(gray[0:2], axis=0)).mean(0)
    return [first] + [np.abs(np.diff(gray[4 * f - 4:4 * f + 1], axis=0)).mean(0) for f in range(1, n_latent)]


def token_motion(motion_maps, gh, gw):
    import cv2

    return np.concatenate([cv2.resize(m, (gw, gh), interpolation=cv2.INTER_AREA).ravel() for m in motion_maps])


def select_tokens(motion, n_tokens, key):
    """Sorted token indices, half drawn from the fastest quarter, seeded by the clip key."""
    rng = np.random.default_rng(key_seed(key))
    fast = np.where(motion >= np.quantile(motion, 0.75))[0]
    pool = np.unique(np.r_[rng.choice(fast, n_tokens // 2, replace=False),
                           rng.choice(len(motion), n_tokens, replace=False)])
    return np.sort(rng.choice(pool, n_tokens, replace=False))


def token_labels(sel, motion, gh, gw):
    """Latent frame, row, column and pixel motion of each selected token."""
    frame, rest = np.divmod(sel, gh * gw)
    row, col = np.divmod(rest, gw)
    return np.c_[frame, row, col, motion[sel]].astype(np.float32)


def kind_key(path):
    kind, key = Path(path).stem.split('__', 1)
    return kind, key


def bank_files(directory, approved):
    """Token files of the bank kinds, with live and AI clips limited to ``approved`` keys."""
    files = []
    for path in sorted(Path(directory).glob('*__*.npz')):
        kind, key = kind_key(path)
        if kind in KINDS and (kind not in ('live', 'ai') or key in approved):
            files.append(path)
    return files


def block_tokens(record, block):
    return np.asarray(record['tok'][[int(b) for b in record['blocks']].index(block)], np.float32)


def normalised_labels(record):
    """Token labels with row and column scaled to [0, 1) by the grid size."""
    lab = np.asarray(record['lab'], np.float32).copy()
    lab[:, 1] /= int(record['grid'][1])
    lab[:, 2] /= int(record['grid'][2])
    return lab


def write_record(path, tok, lab, grid, blocks, **extra):
    path = Path(path)
    tmp = path.parent / f'{path.stem}.{os.getpid()}.tmp.npz'
    np.savez(tmp, tok=np.asarray(tok).astype(np.float16), lab=np.asarray(lab, np.float32), grid=np.asarray(grid),
             blocks=np.asarray(blocks), **extra)
    tmp.replace(path)
