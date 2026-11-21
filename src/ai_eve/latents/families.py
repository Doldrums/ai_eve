"""Families of SAE latents and the paired driver-to-copy test that admits them to the detector."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import make_smoothing_spline
from scipy.stats import wilcoxon

KINDS = ('live', 'ai', 'drv', 'copy', 'drvvae')


def family_gate(shift, up, q, vae_q, fire_copy, gate):
    """Families whose copies rise over their own drivers in a way the VAE alone does not explain."""
    return ((np.asarray(shift) >= gate.shift_min) & (np.asarray(up) >= gate.up_min)
            & (np.asarray(q) < gate.copy_q_max) & (np.asarray(vae_q) >= gate.vae_q_min)
            & (np.asarray(fire_copy) > gate.copy_fire_min))


def bh(p):
    """Benjamini-Hochberg q-values; non-finite p stay NaN."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n:
        order = np.argsort(p[ok])
        ranked = np.minimum.accumulate((p[ok][order] * n / np.arange(1, n + 1))[::-1])[::-1]
        values = np.empty(n)
        values[order] = np.minimum(ranked, 1)
        q[ok] = values
    return q


def paired_shift(clip_mean, index, keys, other, tag, min_pairs=5):
    """Relative change, share of rising pairs and Wilcoxon p from each driver to its ``other`` clip."""
    if len(keys) < min_pairs:
        return {f'{tag}_shift': np.nan, f'{tag}_up': np.nan, f'{tag}_p': np.nan}
    a = np.array([clip_mean[index[(other, k)]] for k in keys])
    d = np.array([clip_mean[index[('drv', k)]] for k in keys])
    p = float(wilcoxon(a, d).pvalue) if np.any(a != d) else 1.0
    return {f'{tag}_shift': float((a.mean() - d.mean()) / (d.mean() + 1e-6)),
            f'{tag}_up': float((a - d > 0).mean()), f'{tag}_p': p}


def driver_pairs(kinds, keys):
    """Row of each (kind, key), the copies that have a driver, and those that also have a VAE pass."""
    index = {(c, k): i for i, (c, k) in enumerate(zip(kinds, keys))}
    copies = [k for c, k in zip(kinds, keys) if c == 'copy' and ('drv', k) in index]
    return index, copies, [k for k in copies if ('drvvae', k) in index]


def latent_centroids(top_idx, top_val, x, n_latents, min_fire):
    """Latents firing on at least ``min_fire`` of the tokens, and their activation-weighted token means."""
    on = top_val.ravel() > 0
    fires = np.bincount(top_idx.ravel()[on], minlength=n_latents)
    active = np.where(fires / len(x) >= min_fire)[0]
    slot_of = np.full(n_latents, -1)
    slot_of[active] = np.arange(len(active))
    rows, cols = np.where((slot_of[top_idx] >= 0) & (top_val > 0))
    slot = slot_of[top_idx[rows, cols]]
    weight = top_val[rows, cols]
    centroid = np.zeros((len(active), x.shape[1]))
    np.add.at(centroid, slot, x[rows] * weight[:, None])
    total = np.bincount(slot, weights=weight, minlength=len(active))
    return active, centroid / np.maximum(total, 1e-6)[:, None]


def knn_affinity(centroids, k):
    z = centroids - centroids.mean(0)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    cos = z @ z.T
    neighbours = np.argsort(-cos, 1)[:, 1:k + 1].ravel()
    rows = np.repeat(np.arange(len(cos)), k)
    graph = sp.csr_matrix((np.clip(cos[rows, neighbours], 1e-4, None), (rows, neighbours)), shape=cos.shape)
    return graph.maximum(graph.T)


def spectral_families(centroids, k, n_clusters, seed=0):
    from sklearn.cluster import SpectralClustering

    model = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='cluster_qr',
                               random_state=seed)
    return model.fit_predict(knn_affinity(centroids, k))


def manifoldness(points):
    """Share of variance a smooth curve along the 1-D Isomap order explains, the order, positions and top-3 PC share."""
    from sklearn.manifold import Isomap

    n = len(points)
    z = points - points.mean(0)
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    y = z @ vt[:10].T
    t = Isomap(n_neighbors=min(6, n - 1), n_components=1).fit_transform(y)[:, 0]
    order = np.argsort(t)
    s = (t[order] - t[order].min()) / (np.ptp(t) + 1e-9) + np.arange(n) * 1e-6
    curve = np.stack([make_smoothing_spline(s, y[order, j], lam=1e-3 * n)(s) if n >= 5 else y[order, j]
                      for j in range(y.shape[1])], 1)
    r2 = 1 - ((y[order] - curve) ** 2).sum() / (y ** 2).sum()
    return float(r2), order, s, float((sv ** 2 / (sv ** 2).sum())[:3].sum())


def member_activations(top_idx, top_val, members, chunk=50000):
    members = np.asarray(members)
    out = np.zeros((len(top_idx), len(members)))
    for start in range(0, len(top_idx), chunk):
        hit = top_idx[start:start + chunk, :, None] == members[None, None]
        out[start:start + chunk] = (hit * top_val[start:start + chunk, :, None]).sum(1)
    return out


def clip_means(token_values, clip_of, n_clips):
    return np.bincount(clip_of, weights=token_values, minlength=n_clips) / np.bincount(clip_of, minlength=n_clips)


def describe_family(members, s, r2, ev3, top_idx, top_val, clip_of, kinds, index, copies, vae):
    total = member_activations(top_idx, top_val, members).sum(1)
    on = total > 0
    token_kind = kinds[clip_of]
    family = dict(members=members, order=s.tolist(), manifold_r2=r2, ev3=ev3, fire=float(on.mean()),
                  fire_by_class={k: float(on[token_kind == k].mean()) for k in KINDS if (token_kind == k).any()})
    means = clip_means(total, clip_of, len(kinds))
    family.update(paired_shift(means, index, copies, 'copy', 'gen'))
    family.update(paired_shift(means, index, vae, 'drvvae', 'vae'))
    return family


def find_families(top_idx, top_val, x, clip_of, kinds, keys, cfg, n_latents):
    """Families of ``min_size`` to ``max_size`` latents with their paired tests, BH-corrected over families."""
    active, centroids = latent_centroids(top_idx, top_val, x, n_latents, cfg.min_fire)
    labels = spectral_families(centroids, cfg.knn, max(len(active) // cfg.per_cluster, cfg.min_clusters))
    kinds, keys = np.asarray(kinds), np.asarray(keys)
    index, copies, vae = driver_pairs(kinds, keys)
    families = []
    for label in np.unique(labels):
        ii = np.where(labels == label)[0]
        if cfg.min_size <= len(ii) <= cfg.max_size:
            r2, order, s, ev3 = manifoldness(centroids[ii])
            members = [int(active[q]) for q in ii[order]]
            families.append(describe_family(members, s, r2, ev3, top_idx, top_val, clip_of, kinds,
                                            index, copies, vae))
    for tag in ('gen', 'vae'):
        for family, q in zip(families, bh([f[f'{tag}_p'] for f in families])):
            family[f'{tag}_q'] = float(q)
    families.sort(key=lambda f: -f['manifold_r2'])
    return dict(families=families, n_active=int(len(active)))
