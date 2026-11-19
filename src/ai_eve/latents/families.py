"""Latent families of a generator: SAE latents grouped by their token centroids,
and the paired driver -> copy test that decides which families enter the detector.

All functions are pure numpy / scikit-learn on arrays: ``top_idx`` / ``top_val``
are the TopK SAE codes of every bank token ([tokens, k] latent ids and values),
``x`` the standardised tokens, ``clip_of`` the bank clip of each token.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import make_smoothing_spline
from scipy.stats import wilcoxon

KINDS = ('live', 'ai', 'drv', 'copy', 'drvvae')


def family_gate(shift, up, q, vae_q, fire_copy, gate):
    """Families whose copies move away from their own drivers and the VAE does not explain it."""
    return ((np.asarray(shift) >= gate.mgen_shift_min) & (np.asarray(up) >= gate.mgen_up_min)
            & (np.asarray(q) < gate.mgen_q_max) & (np.asarray(vae_q) >= gate.mvae_q_min)
            & (np.asarray(fire_copy) > gate.fire_copy_min))


def bh(p):
    """Benjamini-Hochberg q-values; non-finite p stay NaN."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n:
        order = np.argsort(pv)
        qq = np.minimum.accumulate((pv[order] * n / np.arange(1, n + 1))[::-1])[::-1]
        out = np.empty(n)
        out[order] = np.minimum(qq, 1)
        q[ok] = out
    return q


def paired_shift(clip_mean, index, keys, other, tag, min_pairs=5):
    """Change of a family's clip mean from each driver to its own ``other`` clip.

    ``index`` maps (kind, key) to a row of ``clip_mean``. Returns the relative change
    of the means, the share of pairs going up and the two-sided Wilcoxon p.
    """
    if len(keys) < min_pairs:
        return {f'{tag}_shift': np.nan, f'{tag}_up': np.nan, f'{tag}_p': np.nan}
    a = np.array([clip_mean[index[(other, k)]] for k in keys])
    d = np.array([clip_mean[index[('drv', k)]] for k in keys])
    diff = a - d
    p = float(wilcoxon(a, d).pvalue) if np.any(diff != 0) else 1.0
    return {f'{tag}_shift': float((a.mean() - d.mean()) / (d.mean() + 1e-6)),
            f'{tag}_up': float((diff > 0).mean()), f'{tag}_p': p}


def driver_pairs(kinds, keys):
    """Index (kind, key) -> row, copy keys with a driver, and those with a VAE pass too."""
    index = {(c, k): i for i, (c, k) in enumerate(zip(kinds, keys))}
    copies = [k for c, k in zip(kinds, keys) if c == 'copy' and ('drv', k) in index]
    return index, copies, [k for k in copies if ('drvvae', k) in index]


def fire_counts(top_idx, top_val, n_latents):
    keep = top_val.ravel() > 0
    return np.bincount(top_idx.ravel()[keep], minlength=n_latents)


def latent_centroids(top_idx, top_val, x, n_latents, min_fire):
    """Active latents (firing on >= ``min_fire`` of tokens) and their activation-weighted token centroids."""
    active = np.where(fire_counts(top_idx, top_val, n_latents) / len(x) >= min_fire)[0]
    pos = np.full(n_latents, -1)
    pos[active] = np.arange(len(active))
    rows, cols = np.where((pos[top_idx] >= 0) & (top_val > 0))
    slot = pos[top_idx[rows, cols]]
    weight = top_val[rows, cols]
    centroid = np.zeros((len(active), x.shape[1]))
    np.add.at(centroid, slot, x[rows] * weight[:, None])
    total = np.bincount(slot, weights=weight, minlength=len(active))
    return active, centroid / np.maximum(total, 1e-6)[:, None]


def knn_affinity(centroids, k):
    """Symmetric k-nearest-neighbour graph of centred, normalised centroids (cosine)."""
    z = centroids - centroids.mean(0)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    cos = z @ z.T
    nb = np.argsort(-cos, 1)[:, 1:k + 1]
    rows = np.repeat(np.arange(len(cos)), k)
    w = sp.csr_matrix((np.clip(cos[rows, nb.ravel()], 1e-4, None), (rows, nb.ravel())), shape=cos.shape)
    return w.maximum(w.T)


def spectral_families(centroids, k, n_clusters, seed=0):
    """Cluster label of every active latent (spectral clustering of the kNN graph)."""
    from sklearn.cluster import SpectralClustering

    graph = knn_affinity(centroids, k)
    model = SpectralClustering(n_clusters=n_clusters, affinity='precomputed',
                               assign_labels='cluster_qr', random_state=seed)
    return model.fit_predict(graph)


def manifoldness(points):
    """1-D Isomap order of member centroids and the share of variance a smooth curve explains.

    Returns (r2, order, position in [0, 1], variance share of the top 3 PCs).
    """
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
    ev = sv ** 2 / (sv ** 2).sum()
    return float(r2), order, s, float(ev[:3].sum())


def member_activations(top_idx, top_val, members, chunk=50000):
    """[tokens, members] activation of each member latent."""
    members = np.asarray(members)
    out = np.zeros((len(top_idx), len(members)))
    for q in range(0, len(top_idx), chunk):
        eq = top_idx[q:q + chunk, :, None] == members[None, None]
        out[q:q + chunk] = (eq * top_val[q:q + chunk, :, None]).sum(1)
    return out


def clip_means(token_values, clip_of, n_clips):
    total = np.bincount(clip_of, weights=token_values, minlength=n_clips)
    return total / np.bincount(clip_of, minlength=n_clips)


def find_families(top_idx, top_val, x, clip_of, kinds, keys, cfg, n_latents):
    """Families of 'min_size'..'max_size' latents with their copy / VAE tests (BH over families)."""
    active, centroids = latent_centroids(top_idx, top_val, x, n_latents, cfg.min_fire)
    labels = spectral_families(centroids, cfg.knn, max(len(active) // cfg.per_cluster, cfg.min_clusters))
    kinds, keys = np.asarray(kinds), np.asarray(keys)
    token_kind = kinds[clip_of]
    index, copies, vae = driver_pairs(kinds, keys)
    families = []
    for c in np.unique(labels):
        ii = np.where(labels == c)[0]
        if not cfg.min_size <= len(ii) <= cfg.max_size:
            continue
        r2, order, s, ev3 = manifoldness(centroids[ii])
        members = [int(active[q]) for q in ii[order]]
        total = member_activations(top_idx, top_val, members).sum(1)
        on = total > 0
        fam = dict(members=members, order=s.tolist(), manifold_r2=r2, ev3=ev3, fire=float(on.mean()),
                   fire_by_class={k: float(on[token_kind == k].mean()) for k in KINDS if (token_kind == k).any()})
        cm = clip_means(total, clip_of, len(kinds))
        fam.update(paired_shift(cm, index, copies, 'copy', 'gen'))
        fam.update(paired_shift(cm, index, vae, 'drvvae', 'vae'))
        families.append(fam)
    for tag in ('gen', 'vae'):
        for fam, q in zip(families, bh([f[f'{tag}_p'] for f in families])):
            fam[f'{tag}_q'] = float(q)
    families.sort(key=lambda f: -f['manifold_r2'])
    return dict(families=families, n_active=int(len(active)))
