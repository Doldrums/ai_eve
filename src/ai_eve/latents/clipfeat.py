"""Per-clip features of latent families, matched for motion.

Half of each clip's bank tokens come from its fastest positions and motion differs
between kinds of clips, so a family's clip feature is the mean over global motion
deciles of the clip's per-decile mean activation: every clip is weighted the same
over motion. The deciles are fixed on the bank and reused for new clips.
"""

from __future__ import annotations

import numpy as np

from .families import bh, driver_pairs, member_activations, paired_shift


def motion_edges(motion, n_bins=10):
    """Bin edges (n_bins + 1 quantiles) of token motion over the whole bank."""
    return np.quantile(motion, np.linspace(0, 1, n_bins + 1))


def motion_bins(motion, edges):
    n_bins = len(edges) - 1
    return np.clip(np.digitize(motion, edges[1:-1]), 0, n_bins - 1)


def motion_matched_mean(values, bins, n_bins):
    """Mean over the motion bins present of the per-bin mean of ``values`` (one clip)."""
    means = [values[bins == b].mean() for b in range(n_bins) if (bins == b).any()]
    return float(np.mean(means)) if means else np.nan


def bank_clip_features(totals, clip_of, bins, n_clips, n_bins):
    """Plain and motion-matched clip means of family activations for all bank clips.

    ``totals`` is [tokens, families] (summed member activation per token).
    """
    plain = np.zeros((n_clips, totals.shape[1]), np.float32)
    matched = np.zeros_like(plain)
    cell = clip_of * n_bins + bins
    counts = np.bincount(cell, minlength=n_clips * n_bins).reshape(n_clips, n_bins)
    per_clip = np.bincount(clip_of, minlength=n_clips)
    for i in range(totals.shape[1]):
        tot = totals[:, i]
        plain[:, i] = np.bincount(clip_of, weights=tot, minlength=n_clips) / per_clip
        sums = np.bincount(cell, weights=tot, minlength=n_clips * n_bins).reshape(n_clips, n_bins)
        with np.errstate(invalid='ignore'):
            per_bin = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
            matched[:, i] = np.nanmean(per_bin, 1)
    return plain, matched


def family_totals(top_idx, top_val, families):
    """[tokens, families] summed activation of every family's members."""
    return np.stack([member_activations(top_idx, top_val, f['members']).sum(1) for f in families], 1)


def paired_statistics(plain, matched, kinds, keys):
    """Copy and VAE tests per family on plain (gen_, vae_) and motion-matched (mgen_, mvae_) means."""
    index, copies, vae = driver_pairs(np.asarray(kinds), np.asarray(keys))
    out = {}
    n = plain.shape[1]
    for tag, other, pair_keys in (('gen', 'copy', copies), ('vae', 'drvvae', vae)):
        for prefix, values in (('', plain), ('m', matched)):
            res = [paired_shift(values[:, i], index, pair_keys, other, tag) for i in range(n)]
            for stat in ('up', 'p'):
                out[f'{prefix}{tag}_{stat}'] = np.array([r[f'{tag}_{stat}'] for r in res], np.float32)
            out[f'{prefix}{tag}_q'] = bh(out[f'{prefix}{tag}_p']).astype(np.float32)
        if pair_keys:
            drv = np.array([matched[index[('drv', k)]] for k in pair_keys]).mean(0)
            gen = np.mean([matched[index[(other, k)]] for k in pair_keys], 0)
            out[f'm{tag}_shift'] = ((gen - drv) / (drv + 1e-6)).astype(np.float32)
        else:
            out[f'm{tag}_shift'] = np.full(n, np.nan, np.float32)
    return out


def clip_feature_ext(top_idx, top_val, motion, families, edges):
    """Motion-matched feature of every family for one new clip's tokens."""
    bins = motion_bins(motion, edges)
    n_bins = len(edges) - 1
    return np.array([motion_matched_mean(member_activations(top_idx, top_val, f['members']).sum(1),
                                         bins, n_bins) for f in families], np.float32)


def bank_record(families, plain, matched, kinds, keys):
    """The clipfeat bank as saved: features, keys and the per-family statistics."""
    record = dict(feat=plain, feat_mot=matched, kind=np.asarray(kinds), key=np.asarray(keys),
                  gen_shift=np.array([f['gen_shift'] for f in families], np.float32),
                  vae_shift=np.array([f['vae_shift'] for f in families], np.float32),
                  fire_drv=np.array([f['fire_by_class'].get('drv', np.nan) for f in families], np.float32),
                  fire_copy=np.array([f['fire_by_class'].get('copy', np.nan) for f in families], np.float32))
    record.update(paired_statistics(plain, matched, kinds, keys))
    return record
