import numpy as np
import pytest

from ai_eve.models import v73_fit as F


def data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    groups = np.array([f'g{i % 24}' if yy else f'h{i % 24}' for i, yy in enumerate(y)])
    probe = rng.normal(size=(n, 6)) + y[:, None] * 0.8
    block = rng.normal(size=(n, 2)) + y[:, None] * 0.5
    block[rng.random(n) < 0.1, 0] = np.nan
    cells = np.array(['a' if i % 3 else 'b' for i in range(n)])
    return probe, [block], y, groups, cells


def test_terciles_and_missing():
    t = F.terciles([1, 2, 3, 4, 5, 6, np.nan])
    assert t.tolist() == [0, 0, 1, 1, 2, 2, 3]


def test_balancing_weights_equal_per_cell_and_zero_for_one_class_cells():
    cells = np.array(['a'] * 4 + ['b'] * 2)
    y = np.array([1, 0, 0, 0, 1, 1])
    w = F.balancing_weights(cells, y)
    assert w[4:].tolist() == [0, 0]
    assert w[0] == pytest.approx(w[1:4].sum())
    assert w[:4].mean() == pytest.approx(1)


def test_group_folds_keep_groups_apart():
    _, _, y, groups, _ = data()
    for tr, te in F.group_folds(5, 0, y, groups):
        assert not set(groups[tr]) & set(groups[te])


def test_block_fill_live_and_pooled():
    train = np.array([[1.0, np.nan], [3.0, np.nan], [10.0, 5.0]])
    y = np.array([0, 0, 1])
    assert F.block_fill(train, y, 'pooled').tolist() == [3.0, 5.0]
    live = F.block_fill(train, y, 'live')
    assert live[0] == 2.0 and np.isnan(live[1])


def test_cross_fit_final_fit_and_scoring_separate_classes():
    probe, blocks, y, groups, cells = data()
    recipe = F.Recipe(max_iter=500)
    oof = F.cross_val_scores(probe, blocks, y, groups, cells, recipe)
    auc, c1, c5 = F.metrics(oof, y)
    assert auc > 0.85 and 0 <= c1 <= c5 <= 1
    pr, fu, med = F.fit_final(probe, blocks, y, groups, cells, recipe)
    scores = F.score_clips(pr, fu, med, probe, blocks)
    assert np.isfinite(scores).all() and scores[y == 1].mean() > scores[y == 0].mean()


def test_live_thresholds_are_seeded_and_ordered():
    probe, blocks, y, groups, cells = data()
    s = probe.sum(1)
    a = F.live_thresholds(s, y, groups, 50, 0, 0.9)
    assert a == F.live_thresholds(s, y, groups, 50, 0, 0.9) and a[0] >= a[1]


def test_resolution_group():
    assert F.resolution_group(720, 1280, ['720x1280']) == '720x1280'
    assert F.resolution_group(721.0, 1280, ['720x1280']) == 'other'
