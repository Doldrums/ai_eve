import numpy as np
import pytest

from ai_eve.v7 import rhythm as R


def period4_table(amp=0.2, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    E = np.ones((R.K, R.W)) + noise * rng.normal(size=(R.K, R.W))
    E += amp * (np.arange(R.K) % 4 == 0)[:, None]               # windows starting on the latent grid
    return E


def test_profile_of_a_flat_table_is_zero():
    assert np.allclose(R.profile(np.ones((R.K, R.W))), 0)


def test_period_four_pattern_concentrates_power_on_the_comb():
    s = R.scores(period4_table())
    assert s['C4'] > 0.99 and s['per_pk'] == pytest.approx(4.0, abs=0.3) and s['amp'] > 0
    assert R.scores(period4_table(amp=0.0, noise=0.05))['C4'] < 0.6


def test_aggregate_needs_both_segments():
    a, b = period4_table(), period4_table(amp=0.1)
    agg = R.aggregate([a, b])
    assert set(agg) == {'Ppk', 'C4', 'amp'}
    assert agg['amp'] == pytest.approx((R.scores(a)['amp'] + R.scores(b)['amp']) / 2)
    assert R.aggregate([a]) is None


def test_segment_start_and_size_cap():
    assert R.segment_start('0', 300, 0) == 0
    assert R.segment_start('mid', 300, 12) == 150 - 18 - 12
    assert R.segment_start('mid', 20, 12) == 0
    assert R.cap_size(1920, 1080) == (480, 848)
    assert R.cap_size(360, 640) == (640, 352)                 # 22.5 rounds to 22 multiples of 16
    assert R.resize_frames([np.zeros((360, 640, 3), np.uint8)])[0].shape == (352, 640, 3)
