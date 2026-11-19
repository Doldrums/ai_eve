"""Token banks of a generator: which tokens of a clip are kept, and the bank files.

A bank file ``<kind>__<key>.npz`` holds ``tok`` [blocks, tokens, d] (float16),
``lab`` [tokens, 4] = (latent frame, row, column, pixel motion), ``grid`` (frames,
rows, columns) and ``blocks``. Half of a clip's tokens are drawn from its fastest
quarter of positions by pixel motion, the rest uniformly; the draw is seeded by
the clip key, so a clip always gets the same tokens.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

KINDS = ('live', 'ai', 'drv', 'copy', 'drvvae')


def key_seed(key):
    """Seed of a clip's token draw: first 24 bits of the MD5 of its key."""
    return int(hashlib.md5(key.encode()).hexdigest()[:6], 16)


def latent_frame_motion(gray):
    """Mean absolute frame difference per latent frame of a 4x temporally compressed VAE.

    ``gray`` [frames, h, w]; latent frame 0 covers video frame 0 (|f1 - f0|), latent
    frame f >= 1 covers video frames 4f-3 .. 4f (differences from 4f-4 to 4f).
    """
    gray = np.asarray(gray, np.float32)
    n_latent = (len(gray) - 1) // 4 + 1
    out = [np.abs(np.diff(gray[0:2], axis=0)).mean(0)]
    out += [np.abs(np.diff(gray[4 * f - 4:4 * f + 1], axis=0)).mean(0) for f in range(1, n_latent)]
    return out


def token_motion(motion_maps, gh, gw):
    """Per-token pixel motion: each latent-frame map area-resized to the token grid, flattened."""
    import cv2

    return np.concatenate([cv2.resize(m, (gw, gh), interpolation=cv2.INTER_AREA).ravel()
                           for m in motion_maps])


def select_tokens(motion, n_tokens, key):
    """Sorted token indices: half from the fastest 25 %, the rest uniform, ``n_tokens`` in all."""
    rng = np.random.default_rng(key_seed(key))
    fast = np.where(motion >= np.quantile(motion, 0.75))[0]
    pool = np.unique(np.r_[rng.choice(fast, n_tokens // 2, replace=False),
                           rng.choice(len(motion), n_tokens, replace=False)])
    return np.sort(rng.choice(pool, n_tokens, replace=False))


def token_labels(sel, motion, gh, gw):
    """[tokens, 4] float32: latent frame, row, column, pixel motion of the selected tokens."""
    frame, rest = np.divmod(sel, gh * gw)
    row, col = np.divmod(rest, gw)
    return np.c_[frame, row, col, motion[sel]].astype(np.float32)


def kind_key(path):
    """('kind', 'key') of a bank file name ``<kind>__<key>.npz``."""
    stem = os.path.basename(str(path))[:-4]
    kind, key = stem.split('__', 1)
    return kind, key


def bank_files(directory, approved=None, listing=None):
    """Bank files of the kinds in KINDS, sorted; live / AI clips only when in ``approved``.

    ``listing`` (file names) replaces the directory scan, to reproduce a recorded bank.
    """
    directory = Path(directory)
    if listing is not None:
        return [directory / name for name in listing]
    out = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith('.npz') or name.startswith('_') or '__' not in name:
            continue
        kind, key = kind_key(name)
        if kind not in KINDS or (kind in ('live', 'ai') and approved is not None and key not in approved):
            continue
        out.append(directory / name)
    return out


def approved_keys(items, votes, rejecting):
    """Our live / AI clips with a vote and no rejecting label (the clean-label set)."""
    rejecting = set(rejecting)
    return {x['id'] for x in items if x['set'] in ('ai', 'live') and x['id'] in votes
            and not any(v['label'] in rejecting for v in votes[x['id']].values())}


def block_tokens(record, block):
    """Tokens of one block of a bank record (index of ``block`` in its ``blocks``)."""
    blocks = [int(b) for b in record['blocks']]
    return np.asarray(record['tok'][blocks.index(block)], np.float32)


def normalised_labels(record):
    """Token labels with row and column divided by the grid size (as the family stages use)."""
    lab = np.asarray(record['lab'], np.float32).copy()
    lab[:, 1] /= int(record['grid'][1])
    lab[:, 2] /= int(record['grid'][2])
    return lab


def write_record(path, tok, lab, grid, blocks, **extra):
    """Write one bank file atomically (tokens stored as float16)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'_tmp.{os.getpid()}.{path.name}'
    with open(tmp, 'wb') as handle:
        np.savez(handle, tok=np.asarray(tok).astype(np.float16), lab=np.asarray(lab, np.float32),
                 grid=np.asarray(grid), blocks=np.asarray(blocks), **extra)
    tmp.replace(path)
