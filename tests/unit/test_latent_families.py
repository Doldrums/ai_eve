from types import SimpleNamespace

import numpy as np
import pytest

from ai_eve.latents import clipfeat as CF
from ai_eve.latents import families as FAM

GATE = SimpleNamespace(mgen_shift_min=0.5, mgen_up_min=0.7, mgen_q_max=0.05, mvae_q_min=0.05, fire_copy_min=0.01)


def test_bh_matches_hand_computation_and_keeps_nan():
    q = FAM.bh([0.01, 0.04, np.nan, 0.03])
    assert q[0] == pytest.approx(0.03) and q[1] == pytest.approx(0.04) and q[3] == pytest.approx(0.04)
    assert np.isnan(q[2])


def test_family_gate_needs_every_condition():
    keep = FAM.family_gate([0.6, 0.6, 0.4, 0.6, 0.6], [0.8, 0.8, 0.8, 0.6, 0.8], [0.01, 0.01, 0.01, 0.01, 0.01],
                           [0.5, 0.01, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1, 0.0], GATE)
    assert keep.tolist() == [True, False, False, False, False]


def paired_bank(n=8):
    kinds = ['drv'] * n + ['copy'] * n + ['drvvae'] * n + ['live']
    keys = [f'k{i}' for i in range(n)] * 3 + ['x']
    return np.array(kinds), np.array(keys)


def test_paired_shift_sees_copies_rise_over_their_drivers():
    kinds, keys = paired_bank()
    index, copies, vae = FAM.driver_pairs(kinds, keys)
    assert len(copies) == 8 and vae == copies
    mean = np.r_[np.arange(8) + 1.0, np.arange(8) + 3.0, np.arange(8) + 1.0, [0]]
    out = FAM.paired_shift(mean, index, copies, 'copy', 'gen')
    assert out['gen_up'] == 1.0 and out['gen_shift'] == pytest.approx(2 / 4.5, rel=1e-5) and out['gen_p'] < 0.05
    assert FAM.paired_shift(mean, index, vae, 'drvvae', 'vae')['vae_p'] == 1.0
    assert np.isnan(FAM.paired_shift(mean, index, copies[:3], 'copy', 'gen')['gen_p'])


def test_centroids_weight_tokens_by_activation():
    top_idx = np.array([[0, 1], [0, 2], [1, 2]])
    top_val = np.array([[1.0, 0.0], [3.0, 1.0], [2.0, 2.0]])
    x = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    active, cen = FAM.latent_centroids(top_idx, top_val, x, 4, 0.3)
    assert active.tolist() == [0, 1, 2]
    assert cen[0].tolist() == [3.0, 0.0] and cen[1].tolist() == [0.0, 4.0] and cen[2].tolist() == [4 / 3, 8 / 3]


def test_member_activations_sum_only_members():
    top_idx = np.array([[0, 5], [5, 7]])
    top_val = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert FAM.member_activations(top_idx, top_val, [5, 7]).tolist() == [[2.0, 0.0], [3.0, 4.0]]


def test_motion_matched_mean_weights_bins_equally():
    values = np.array([1.0, 1.0, 1.0, 5.0])
    bins = np.array([0, 0, 0, 1])
    assert CF.motion_matched_mean(values, bins, 2) == 3.0
    edges = CF.motion_edges(np.arange(100.0), 10)
    assert CF.motion_bins(np.array([0.0, 99.0, 55.0]), edges).tolist() == [0, 9, 5]


def test_bank_features_and_record():
    kinds, keys = paired_bank()
    n_clips = len(kinds)
    clip_of = np.repeat(np.arange(n_clips), 4)
    rng = np.random.default_rng(0)
    top_idx = rng.integers(0, 6, size=(len(clip_of), 3))
    top_val = rng.random((len(clip_of), 3))
    bins = np.tile([0, 1, 2, 3], n_clips)
    fams = [dict(members=[0, 1], gen_shift=0.1, vae_shift=0.0, fire_by_class={'drv': 0.5, 'copy': 0.6}),
            dict(members=[2], gen_shift=0.2, vae_shift=0.1, fire_by_class={})]
    totals = CF.family_totals(top_idx, top_val, fams)
    plain, matched = CF.bank_clip_features(totals, clip_of, bins, n_clips, 4)
    assert plain.shape == (n_clips, 2) and np.allclose(plain, matched)    # one token per bin per clip
    rec = CF.bank_record(fams, plain, matched, kinds, keys)
    for name in ('mgen_shift', 'mgen_up', 'mgen_q', 'mvae_q', 'fire_copy'):
        assert rec[name].shape == (2,)
    assert np.isnan(rec['fire_copy'][1])
    one = CF.clip_feature_ext(top_idx[:4], top_val[:4], np.array([0.0, 1, 2, 3]), fams,
                              np.array([0.0, 1, 2, 3, 4]))
    assert np.allclose(one, matched[0])


def test_find_families_on_two_separate_groups():
    rng = np.random.default_rng(1)
    n_latents, k = 24, 2
    centres = np.r_[rng.normal(size=(12, 8)) + 5, rng.normal(size=(12, 8)) - 5]
    tokens, idx, val, clip_of = [], [], [], []
    kinds, keys = paired_bank(6)
    for t in range(600):
        a, b = rng.choice(n_latents, 2, replace=False)
        tokens.append(centres[a] + centres[b])
        idx.append([a, b])
        val.append([1.0, 0.5])
        clip_of.append(t % len(kinds))
    cfg = SimpleNamespace(min_fire=0.001, knn=4, per_cluster=12, min_clusters=2, min_size=3, max_size=20)
    out = FAM.find_families(np.array(idx), np.array(val), np.array(tokens), np.array(clip_of), kinds, keys,
                            cfg, n_latents)
    assert out['n_active'] == n_latents and out['families']
    for fam in out['families']:
        assert {'members', 'gen_q', 'vae_q', 'manifold_r2', 'fire_by_class'} <= set(fam)
