"""Stages that turn token files into an SAE, latent families and family features."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models.v73_config import expand
from . import clipfeat
from .families import find_families
from .sae import load_sae, save_sae, standardisation, topk_codes, train_sae
from .tokens import block_tokens, kind_key, normalised_labels


@dataclass
class BankCodes:
    x: np.ndarray
    lab: np.ndarray
    clip_of: np.ndarray
    top_idx: np.ndarray
    top_val: np.ndarray
    kinds: np.ndarray
    keys: np.ndarray


def save_atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'{path.stem}.{os.getpid()}.tmp{path.suffix}'
    write(tmp)
    tmp.replace(path)


def sae_stage(files, block, cfg, out, log):
    tokens = np.concatenate([block_tokens(np.load(f), block) for f in files])
    mu, sd = standardisation(tokens)
    log(f'SAE on {tokens.shape[0]} tokens of {len(files)} clips')
    save_sae(Path(out), train_sae((tokens - mu) / sd, cfg, log=log), mu, sd)


def encode_bank(files, sae_path, k, block):
    model, mu, sd = load_sae(sae_path, k)
    parts = []
    for i, path in enumerate(files):
        record = np.load(path)
        x, top_idx, top_val = topk_codes(model, block_tokens(record, block), mu, sd)
        parts.append((x, normalised_labels(record), np.full(len(x), i), top_idx, top_val))
    names = [kind_key(f) for f in files]
    return BankCodes(*(np.concatenate(column) for column in zip(*parts)),
                     np.array([n[0] for n in names]), np.array([n[1] for n in names]))


def families_stage(codes, cfg, n_latents, out):
    result = find_families(codes.top_idx, codes.top_val, codes.x.astype(np.float64), codes.clip_of,
                           codes.kinds, codes.keys, cfg, n_latents)
    save_atomic(out, lambda p: p.write_text(json.dumps(result, indent=1, default=float), encoding='utf-8'))
    return result


def bank_stage(codes, families, n_bins, out):
    edges = clipfeat.motion_edges(codes.lab[:, 3], n_bins)
    totals = clipfeat.family_totals(codes.top_idx, codes.top_val, families)
    plain, matched = clipfeat.bank_clip_features(totals, codes.clip_of, clipfeat.motion_bins(codes.lab[:, 3], edges),
                                                 len(codes.keys), n_bins)
    record = clipfeat.bank_record(families, plain, matched, codes.kinds, codes.keys, edges)
    save_atomic(out, lambda p: np.savez(p, **record))
    return record


def load_families(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)['families']


def token_features(files, latents, k, block, out):
    """Motion-matched family features of token files of clips outside the bank."""
    model, mu, sd = load_sae(expand(latents.sae), k)
    families = load_families(expand(latents.families))
    edges = np.load(expand(latents.bank))['motion_edges']
    rows = []
    for path in files:
        record = np.load(path)
        _, top_idx, top_val = topk_codes(model, block_tokens(record, block), mu, sd)
        rows.append(clipfeat.clip_feature(top_idx, top_val, record['lab'][:, 3], families, edges))
    save_atomic(out, lambda p: np.savez(p, feat_mot=np.array(rows, np.float32), key=np.array([f.stem for f in files])))
