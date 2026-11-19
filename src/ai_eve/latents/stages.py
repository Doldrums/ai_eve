"""Stages of the latent-family pipeline over a token bank directory.

  train_sae_stage   TopK SAE on every bank token of the chosen block
  encode_bank       SAE codes of the bank clips (approved live / AI, drivers, copies)
  find_stage        families of latents and their copy / VAE tests -> families.json
  clipfeat_stage    plain and motion-matched family features of the bank -> clipfeat.npz
  clipfeat_ext      motion-matched family features of new clips -> _clipfeat_ext.npz

Each stage reads its inputs, calls the pure functions of ``families``,
``clipfeat`` and ``sae``, and writes one output atomically.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import clipfeat as CF
from . import families as FAM
from . import sae as SAE
from .tokens import bank_files, block_tokens, kind_key, normalised_labels


@dataclass
class BankCodes:
    x: np.ndarray            # [tokens, d] standardised tokens
    lab: np.ndarray          # [tokens, 4] frame, row / rows, column / columns, pixel motion
    clip_of: np.ndarray      # [tokens] bank clip index
    top_idx: np.ndarray      # [tokens, k] latent ids
    top_val: np.ndarray      # [tokens, k] activations
    kinds: np.ndarray
    keys: np.ndarray


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'_tmp.{os.getpid()}.{path.name}'
    with open(tmp, 'wb') as handle:
        write(handle)
    tmp.replace(path)


def train_sae_stage(directory, block, cfg, out, device='cuda', log=print):
    """Standardise every token of ``block`` in the bank and fit the SAE (``sae`` config section)."""
    files = bank_files(directory)
    x = np.concatenate([block_tokens(np.load(f), block) for f in files])
    mu, sd = SAE.standardisation(x)
    log(f'tokens {x.shape} from {len(files)} clips')
    model = SAE.train_sae((x - mu) / sd, cfg.n_latents, cfg.k, cfg.steps, cfg.batch, cfg.lr, cfg.seed, device,
                          log=lambda s, loss, fve, dead: log(f'{s} loss {loss:.4f} FVE {fve:.3f} dead {dead:.3f}'))
    SAE.save_sae(Path(out), model, mu, sd)
    return model


def encode_bank(files, model, mu, sd, block, device='cuda'):
    """SAE codes and token labels of every bank file, in file order."""
    xs, labs, clips, idx, val, kinds, keys = [], [], [], [], [], [], []
    for i, path in enumerate(files):
        record = np.load(path)
        x, ti, tv = SAE.topk_codes(model, block_tokens(record, block), mu, sd, device)
        xs.append(x)
        labs.append(normalised_labels(record))
        clips.append(np.full(len(x), i))
        idx.append(ti)
        val.append(tv)
        kind, key = kind_key(path)
        kinds.append(kind)
        keys.append(key)
    return BankCodes(np.concatenate(xs), np.concatenate(labs), np.concatenate(clips), np.concatenate(idx),
                     np.concatenate(val), np.array(kinds), np.array(keys))


def find_stage(codes, cfg, n_latents, out):
    """Families of latents (``families`` config section) -> JSON."""
    result = FAM.find_families(codes.top_idx, codes.top_val, codes.x.astype(np.float64), codes.clip_of,
                               codes.kinds, codes.keys, cfg, n_latents)
    _atomic(out, lambda h: h.write(json.dumps(result, indent=1, default=float).encode()))
    return result


def clipfeat_stage(codes, families, n_bins, out):
    """Bank clip features and per-family paired statistics -> npz."""
    edges = CF.motion_edges(codes.lab[:, 3], n_bins)
    bins = CF.motion_bins(codes.lab[:, 3], edges)
    totals = CF.family_totals(codes.top_idx, codes.top_val, families)
    plain, matched = CF.bank_clip_features(totals, codes.clip_of, bins, len(codes.keys), n_bins)
    record = CF.bank_record(families, plain, matched, codes.kinds, codes.keys)
    _atomic(out, lambda h: np.savez(h, **record))
    return record


def bank_motion(files):
    """Pixel motion of every bank token (the motion deciles are fixed on it)."""
    return np.concatenate([np.load(f)['lab'][:, 3].astype(np.float32) for f in files])


def clipfeat_ext(ext_dir, model, mu, sd, block, families, edges, device='cuda'):
    """Motion-matched features of every token file in ``ext_dir`` -> ``ext_dir/_clipfeat_ext.npz``."""
    ext_dir = Path(ext_dir)
    files = sorted(p for p in ext_dir.glob('*.npz') if not p.name.startswith('_'))
    rows, keys = [], []
    for path in files:
        record = np.load(path)
        _, ti, tv = SAE.topk_codes(model, block_tokens(record, block), mu, sd, device)
        rows.append(CF.clip_feature_ext(ti, tv, record['lab'][:, 3], families, edges))
        keys.append(path.stem)
    feat = np.array(rows, np.float32).reshape(len(rows), len(families))
    _atomic(ext_dir / '_clipfeat_ext.npz', lambda h: np.savez(h, feat_mot=feat, key=np.array(keys)))
    return feat, keys


def load_families(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)['families']
