"""Clip features of latent families, averaged over motion deciles so that motion does not stand in for a family."""

from __future__ import annotations

import numpy as np

from .families import bh, driver_pairs, member_activations, paired_shift


def motion_edges(motion, n_bins):
    return np.quantile(motion, np.linspace(0, 1, n_bins + 1))


def motion_bins(motion, edges):
    return np.clip(np.digitize(motion, edges[1:-1]), 0, len(edges) - 2)


def motion_matched_mean(values, bins, n_bins):
    """Mean over the motion bins present of the per-bin mean of ``values``."""
    means = [values[bins == b].mean() for b in range(n_bins) if (bins == b).any()]
    return float(np.mean(means)) if means else np.nan


def family_totals(top_idx, top_val, families):
    return np.stack([member_activations(top_idx, top_val, f['members']).sum(1) for f in families], 1)


def bank_clip_features(totals, clip_of, bins, n_clips, n_bins):
    """Plain and motion-matched clip means of every family's activation."""
    plain = np.zeros((n_clips, totals.shape[1]), np.float32)
    matched = np.zeros_like(plain)
    cell = clip_of * n_bins + bins
    counts = np.bincount(cell, minlength=n_clips * n_bins).reshape(n_clips, n_bins)
    per_clip = np.bincount(clip_of, minlength=n_clips)
    for i in range(totals.shape[1]):
        plain[:, i] = np.bincount(clip_of, weights=totals[:, i], minlength=n_clips) / per_clip
        sums = np.bincount(cell, weights=totals[:, i], minlength=n_clips * n_bins).reshape(n_clips, n_bins)
        with np.errstate(invalid='ignore'):
            matched[:, i] = np.nanmean(np.where(counts > 0, sums / np.maximum(counts, 1), np.nan), 1)
    return plain, matched


def paired_statistics(plain, matched, kinds, keys):
    """Copy and VAE tests of every family on plain means and, prefixed with m, on motion-matched means."""
    index, copies, vae = driver_pairs(np.asarray(kinds), np.asarray(keys))
    n = plain.shape[1]
    out = {}
    for tag, other, pairs in (('gen', 'copy', copies), ('vae', 'drvvae', vae)):
        for prefix, values in (('', plain), ('m', matched)):
            tests = [paired_shift(values[:, i], index, pairs, other, tag) for i in range(n)]
            for stat in ('up', 'p'):
                out[f'{prefix}{tag}_{stat}'] = np.array([t[f'{tag}_{stat}'] for t in tests], np.float32)
            out[f'{prefix}{tag}_q'] = bh(out[f'{prefix}{tag}_p']).astype(np.float32)
        if pairs:
            drivers = np.array([matched[index[('drv', k)]] for k in pairs]).mean(0)
            generated = np.mean([matched[index[(other, k)]] for k in pairs], 0)
            out[f'm{tag}_shift'] = ((generated - drivers) / (drivers + 1e-6)).astype(np.float32)
        else:
            out[f'm{tag}_shift'] = np.full(n, np.nan, np.float32)
    return out


def bank_record(families, plain, matched, kinds, keys, edges):
    """Bank clip features, the per-family statistics and the motion decile edges."""
    record = dict(feat=plain, feat_mot=matched, kind=np.asarray(kinds), key=np.asarray(keys), motion_edges=edges,
                  gen_shift=np.array([f['gen_shift'] for f in families], np.float32),
                  vae_shift=np.array([f['vae_shift'] for f in families], np.float32),
                  fire_drv=np.array([f['fire_by_class'].get('drv', np.nan) for f in families], np.float32),
                  fire_copy=np.array([f['fire_by_class'].get('copy', np.nan) for f in families], np.float32))
    record.update(paired_statistics(plain, matched, kinds, keys))
    return record


def clip_feature(top_idx, top_val, motion, families, edges):
    """Motion-matched feature of every family for one clip outside the bank."""
    bins = motion_bins(motion, edges)
    totals = family_totals(top_idx, top_val, families)
    return np.array([motion_matched_mean(totals[:, i], bins, len(edges) - 1) for i in range(len(families))],
                    np.float32)
