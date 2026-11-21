"""Fitting of the version 7.3 detector on arrays."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def terciles(values):
    """Tercile 0-2 of each value among the known ones; 3 for missing values."""
    values = np.asarray(values, float)
    edges = np.nanquantile(values, [1 / 3, 2 / 3])
    return np.where(np.isnan(values), 3, np.digitize(values, edges))


def resolution_group(width, height, kept):
    name = f'{int(width)}x{int(height)}'
    return name if name in kept else 'other'


def nuisance_cells(source, resolution, torso_frac, duration):
    tf, du = terciles(torso_frac), terciles(duration)
    return np.array([f'{s}|{r}|{a}|{b}' for s, r, a, b in zip(source, resolution, tf, du)])


def matched_mask(cells, y):
    """Clips whose cell holds both classes."""
    share = {c: y[cells == c].mean() for c in set(cells.tolist())}
    return np.array([0 < share[c] < 1 for c in cells])


def balancing_weights(cells, y):
    """Equal total weight for both classes inside every cell, zero in one-class cells."""
    w = np.zeros(len(y))
    for c in set(cells.tolist()):
        m = cells == c
        pa = y[m].mean()
        if 0 < pa < 1:
            w[m] = np.where(y[m] == 1, 0.5 / pa, 0.5 / (1 - pa))
    return w / w[w > 0].mean()


def lr_fit(features, ix, y, cells, c, max_iter):
    """Scaler and weighted logistic regression fitted on the rows ``ix`` (``features`` holds them in order)."""
    w = balancing_weights(cells[ix], y[ix])
    keep = w > 0
    scaler = StandardScaler().fit(features[keep])
    model = LogisticRegression(C=c, max_iter=max_iter)
    model.fit(scaler.transform(features)[keep], y[ix][keep], sample_weight=w[keep])
    return scaler, model


def decision(fitted, features):
    scaler, model = fitted
    return model.decision_function(scaler.transform(features))


def group_folds(n_splits, seed, y, groups):
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def live_median(values, y):
    return np.nanmedian(values[y == 0], 0)


def fill(values, median):
    return np.where(np.isnan(values), median, values)


def cross_fit_probe(probe_x, ix, y, groups, cells, n_folds, cfg):
    """Probe scores of the rows ``ix``, each from a probe fitted without its group fold."""
    scores = np.zeros(len(ix))
    for a, b in group_folds(n_folds, cfg.seed, y[ix], groups[ix]):
        fitted = lr_fit(probe_x[ix][a], ix[a], y, cells, cfg.probe_c, cfg.max_iter)
        scores[b] = decision(fitted, probe_x[ix][b])
    return scores


def design(probe_x, blocks, y, groups, cells, tr, te, cfg):
    """Fusion inputs of a split: probe score, then the blocks filled with the training live median."""
    f_tr = [cross_fit_probe(probe_x, tr, y, groups, cells, cfg.inner_folds, cfg)[:, None]]
    probe = lr_fit(probe_x[tr], tr, y, cells, cfg.probe_c, cfg.max_iter)
    f_te = [decision(probe, probe_x[te])[:, None]]
    for block in blocks:
        median = live_median(block[tr], y[tr])
        f_tr.append(fill(block[tr], median))
        f_te.append(fill(block[te], median))
    return np.concatenate(f_tr, 1), np.concatenate(f_te, 1)


def cross_val_scores(probe_x, blocks, y, groups, cells, cfg):
    scores = np.zeros(len(y))
    for tr, te in group_folds(cfg.outer_folds, cfg.seed, y, groups):
        f_tr, f_te = design(probe_x, blocks, y, groups, cells, tr, te, cfg)
        scores[te] = decision(lr_fit(f_tr, tr, y, cells, cfg.fusion_c, cfg.max_iter), f_te)
    return scores


def metrics(scores, y, mask=None):
    """AUC and the share of AI clips above the 99th and 95th live percentiles."""
    mask = np.ones(len(y), bool) if mask is None else mask
    yy, ss = y[mask], scores[mask]
    if yy.sum() < 5 or (1 - yy).sum() < 5:
        return float('nan'), float('nan'), float('nan')
    t1, t5 = np.quantile(ss[yy == 0], 0.99), np.quantile(ss[yy == 0], 0.95)
    return float(roc_auc_score(yy, ss)), float((ss[yy == 1] > t1).mean()), float((ss[yy == 1] > t5).mean())


def live_thresholds(scores, y, groups, cfg):
    """T1 and T5: a percentile, over account resamples, of the 99th and 95th live quantiles."""
    live = y == 0
    accounts = np.unique(groups[live])
    by_account = {a: scores[live & (groups == a)] for a in accounts}
    rng = np.random.default_rng(cfg.bootstrap_seed)
    q1, q5 = [], []
    for _ in range(cfg.bootstrap_rounds):
        sample = np.concatenate([by_account[a] for a in rng.choice(accounts, len(accounts))])
        q1.append(np.quantile(sample, 0.99))
        q5.append(np.quantile(sample, 0.95))
    return (float(np.quantile(q1, cfg.bootstrap_percentile)),
            float(np.quantile(q5, cfg.bootstrap_percentile)))


def fit_final(probe_x, blocks, y, groups, cells, cfg):
    """Probe and fusion fitted on every clip, and the live medians that fill missing values."""
    every = np.arange(len(y))
    probe = lr_fit(probe_x, every, y, cells, cfg.probe_c, cfg.max_iter)
    inner = cross_fit_probe(probe_x, every, y, groups, cells, cfg.outer_folds, cfg)
    medians = [live_median(block, y) for block in blocks]
    columns = [inner[:, None]] + [fill(block, m) for block, m in zip(blocks, medians)]
    fusion = lr_fit(np.concatenate(columns, 1), every, y, cells, cfg.fusion_c, cfg.max_iter)
    return probe, fusion, medians


def score_clips(probe, fusion, medians, probe_x, blocks):
    columns = [decision(probe, probe_x)[:, None]]
    columns += [fill(np.asarray(block, float), np.asarray(m)) for block, m in zip(blocks, medians)]
    return decision(fusion, np.concatenate(columns, 1))
