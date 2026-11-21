from types import SimpleNamespace

import numpy as np
import pytest

from ai_eve.models import v73_fit as F

CFG = SimpleNamespace(probe_c=0.01, fusion_c=0.3, max_iter=500, outer_folds=5, inner_folds=3, seed=0,
                      bootstrap_rounds=50, bootstrap_seed=0, bootstrap_percentile=0.9)


def data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    groups = np.array([f'{"g" if yy else "h"}{i % 24}' for i, yy in enumerate(y)])
    probe = rng.normal(size=(n, 6)) + y[:, None] * 0.8
    block = rng.normal(size=(n, 2)) + y[:, None] * 0.5
    block[rng.random(n) < 0.1, 0] = np.nan
    cells = np.array(['a' if i % 3 else 'b' for i in range(n)])
    return probe, [block], y, groups, cells


def test_terciles_put_missing_values_apart():
    assert F.terciles([1, 2, 3, 4, 5, 6, np.nan]).tolist() == [0, 0, 1, 1, 2, 2, 3]


def test_balancing_weights_equal_per_cell_and_zero_for_one_class_cells():
    w = F.balancing_weights(np.array(['a'] * 4 + ['b'] * 2), np.array([1, 0, 0, 0, 1, 1]))
    assert w[4:].tolist() == [0, 0]
    assert w[0] == pytest.approx(w[1:4].sum()) and w[:4].mean() == pytest.approx(1)


def test_group_folds_keep_groups_apart():
    _, _, y, groups, _ = data()
    for tr, te in F.group_folds(5, 0, y, groups):
        assert not set(groups[tr]) & set(groups[te])


def test_live_median_ignores_ai_clips():
    values = np.array([[1.0, np.nan], [3.0, 2.0], [10.0, 5.0]])
    assert F.live_median(values, np.array([0, 0, 1])).tolist() == [2.0, 2.0]


def test_cross_fit_final_fit_and_scoring_separate_classes():
    probe, blocks, y, groups, cells = data()
    oof = F.cross_val_scores(probe, blocks, y, groups, cells, CFG)
    auc, c1, c5 = F.metrics(oof, y)
    assert auc > 0.85 and 0 <= c1 <= c5 <= 1
    probe_fit, fusion, medians = F.fit_final(probe, blocks, y, groups, cells, CFG)
    scores = F.score_clips(probe_fit, fusion, medians, probe, blocks)
    assert np.isfinite(scores).all() and scores[y == 1].mean() > scores[y == 0].mean()


def test_live_thresholds_are_seeded_and_ordered():
    probe, _, y, groups, _ = data()
    t = F.live_thresholds(probe.sum(1), y, groups, CFG)
    assert t == F.live_thresholds(probe.sum(1), y, groups, CFG) and t[0] >= t[1]


def test_resolution_group():
    assert F.resolution_group(720, 1280, ['720x1280']) == '720x1280'
    assert F.resolution_group(721.0, 1280, ['720x1280']) == 'other'
