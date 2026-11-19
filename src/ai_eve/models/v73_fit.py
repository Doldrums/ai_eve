"""Pure fitting of the version 7.3 detector: balancing weights, group cross-fitting,
imputation, metrics and live-calibrated thresholds.

Every function takes arrays and returns arrays or fitted estimators; nothing here
reads or writes files. Numerical choices (float32 probe features, fold seeds, the
order of operations) follow the research build so that the same inputs give the
same model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def terciles(values):
    """Tercile index 0..2 of each value over the non-missing values; missing -> 3."""
    values = np.asarray(values, float)
    edges = np.nanquantile(values, [1 / 3, 2 / 3])
    return np.where(np.isnan(values), 3, np.digitize(values, edges))


def resolution_group(width, height, kept):
    """'WxH' when the resolution is one of ``kept``, else 'other'."""
    name = f'{int(width)}x{int(height)}'
    return name if name in kept else 'other'


def nuisance_cells(source, resolution, torso_frac, duration):
    """Cell label = source x resolution group x person-size tercile x duration tercile."""
    tf, du = terciles(torso_frac), terciles(duration)
    return np.array([f'{s}|{r}|{a}|{b}' for s, r, a, b in zip(source, resolution, tf, du)])


def matched_mask(cells, y):
    """Clips whose cell holds both classes."""
    cells, y = np.asarray(cells), np.asarray(y)
    share = {c: y[cells == c].mean() for c in set(cells.tolist())}
    return np.array([0 < share[c] < 1 for c in cells])


def balancing_weights(cells, y):
    """Inside every cell both classes get equal total weight; one-class cells get 0.

    The weights are rescaled to mean 1 over the clips that keep a weight.
    """
    cells, y = np.asarray(cells), np.asarray(y)
    w = np.zeros(len(y))
    for c in set(cells.tolist()):
        m = cells == c
        pa = y[m].mean()
        if 0 < pa < 1:
            w[m] = np.where(y[m] == 1, 0.5 / pa, 0.5 / (1 - pa))
    return w / w[w > 0].mean()


@dataclass(frozen=True)
class Recipe:
    """Hyper-parameters of the fit (the ``model`` section of the configuration)."""
    probe_c: float = 0.01
    fusion_c: float = 0.3
    max_iter: int = 5000
    outer_folds: int = 5
    inner_folds: int = 3
    seed: int = 0
    impute: str = 'live'


def lr_fit(features, ix, y, cells, c, max_iter):
    """Standardise and fit a weighted logistic regression on the rows ``ix``.

    ``features`` holds the rows of ``ix`` in that order; clips of one-class cells
    (weight 0) are left out of both the scaler and the regression.
    """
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
    """Stratified group k-fold splits of ``len(y)`` clips (shuffled, seeded)."""
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def block_fill(train, y_train, impute):
    """Column fill values for missing entries, learned on the training rows."""
    if impute == 'live':
        return np.nanmedian(train[y_train == 0], 0)
    med = np.nanmedian(train, 0)
    return np.where(np.isnan(med), 0, med)


def fill(values, med):
    return np.where(np.isnan(values), med, values)


def design(probe_x, blocks, y, groups, cells, tr, te, recipe):
    """Fusion design matrices of a train / test split.

    Column 0 is the probe score: cross-fitted inside the training rows, fitted on
    all training rows for the test rows. Further columns are the blocks with
    missing values filled from the training rows.
    """
    inner = np.zeros(len(tr))
    for a, b in group_folds(recipe.inner_folds, recipe.seed, y[tr], groups[tr]):
        fitted = lr_fit(probe_x[tr][a], tr[a], y, cells, recipe.probe_c, recipe.max_iter)
        inner[b] = decision(fitted, probe_x[tr][b])
    fitted = lr_fit(probe_x[tr], tr, y, cells, recipe.probe_c, recipe.max_iter)
    f_tr, f_te = [inner[:, None]], [decision(fitted, probe_x[te])[:, None]]
    for block in blocks:
        med = block_fill(block[tr], y[tr], recipe.impute)
        f_tr.append(fill(block[tr], med))
        f_te.append(fill(block[te], med))
    return np.concatenate(f_tr, 1), np.concatenate(f_te, 1)


def cross_val_scores(probe_x, blocks, y, groups, cells, recipe):
    """Out-of-fold fusion scores of every clip (group k-fold)."""
    scores = np.zeros(len(y))
    for tr, te in group_folds(recipe.outer_folds, recipe.seed, y, groups):
        f_tr, f_te = design(probe_x, blocks, y, groups, cells, tr, te, recipe)
        fitted = lr_fit(f_tr, tr, y, cells, recipe.fusion_c, recipe.max_iter)
        scores[te] = decision(fitted, f_te)
    return scores


def metrics(scores, y, mask=None):
    """AUC and the share of AI above the 99th / 95th live percentile."""
    mask = np.ones(len(y), bool) if mask is None else mask
    yy, ss = np.asarray(y)[mask], np.asarray(scores)[mask]
    if yy.sum() < 5 or (1 - yy).sum() < 5:
        return float('nan'), float('nan'), float('nan')
    t1, t5 = np.quantile(ss[yy == 0], 0.99), np.quantile(ss[yy == 0], 0.95)
    return (float(roc_auc_score(yy, ss)), float((ss[yy == 1] > t1).mean()),
            float((ss[yy == 1] > t5).mean()))


def live_thresholds(scores, y, groups, rounds, seed, percentile):
    """T1 / T5 = ``percentile`` of the 99th / 95th live quantile over account resamples."""
    live = np.asarray(y) == 0
    accounts = np.unique(groups[live])
    by_account = {a: scores[live & (groups == a)] for a in accounts}
    rng = np.random.default_rng(seed)
    q1, q5 = [], []
    for _ in range(rounds):
        pick = rng.choice(accounts, len(accounts))
        sample = np.concatenate([by_account[a] for a in pick])
        q1.append(np.quantile(sample, 0.99))
        q5.append(np.quantile(sample, 0.95))
    return float(np.quantile(q1, percentile)), float(np.quantile(q5, percentile))


def fit_final(probe_x, blocks, y, groups, cells, recipe):
    """Probe and fusion fitted on all clips; fusion sees cross-fitted probe scores.

    Returns (probe, fusion, medians) where medians fill missing block values.
    """
    every = np.arange(len(y))
    probe = lr_fit(probe_x, every, y, cells, recipe.probe_c, recipe.max_iter)
    inner = np.zeros(len(y))
    for a, b in group_folds(recipe.outer_folds, recipe.seed, y, groups):
        inner[b] = decision(lr_fit(probe_x[a], a, y, cells, recipe.probe_c, recipe.max_iter),
                            probe_x[b])
    if recipe.impute == 'live':
        medians = [np.nanmedian(block[y == 0], 0) for block in blocks]
    else:
        medians = [np.nanmedian(block, 0) for block in blocks]
    columns = [inner[:, None]] + [fill(block, med) for block, med in zip(blocks, medians)]
    fusion = lr_fit(np.concatenate(columns, 1), every, y, cells, recipe.fusion_c, recipe.max_iter)
    return probe, fusion, medians


def score_clips(probe, fusion, medians, probe_x, blocks):
    """Fusion scores of new clips; missing block values take the training medians."""
    columns = [decision(probe, probe_x)[:, None]]
    columns += [fill(np.asarray(block, float), np.asarray(med)) for block, med in zip(blocks, medians)]
    return decision(fusion, np.concatenate(columns, 1))
