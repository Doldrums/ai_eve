import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ai_eve.v7 import model as v7

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'v7' / 'fusion_tiny.json'


def hand_score(row):
    d = json.loads(FIXTURE.read_text())
    x = np.array(row, float)
    x[6] = np.log(max(x[6], 1e-4))
    x = np.where(np.isfinite(x), x, d['med'])
    x = np.clip(x, d['lo'], d['hi'])[d['cols']]
    return float(((x - np.array(d['scaler_mean'])) / np.array(d['scaler_scale'])) @ np.array(d['coef'])
                 + d['intercept'])


def test_fusion_matches_hand_computation_with_missing_and_clipped_values():
    fusion = v7.load_fusion(str(FIXTURE))
    rows = [[1.0, -0.7, 0.1, 0.02, 0.4, 0.3, 0.02, 2.0],
            [20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -3.0],   # det clipped, blur and rhythm missing
            [-1.0, -0.4, -0.2, 0.0, 0.2, 0.5, 0.0, 0.5]]                    # amp 0 hits the log floor
    assert fusion.score(rows) == pytest.approx([hand_score(r) for r in rows], abs=1e-12)


def test_fusion_dict_round_trip_and_validation():
    d = json.loads(FIXTURE.read_text())
    fusion = v7.Fusion.from_dict(d)
    again = v7.Fusion.from_dict(fusion.to_dict())
    assert again.score([[0.0] * 8]) == pytest.approx(fusion.score([[0.0] * 8]))
    with pytest.raises(ValueError, match='names'):
        v7.Fusion.from_dict(dict(d, names=list(reversed(d['names']))))
    with pytest.raises(ValueError, match='coef'):
        v7.Fusion.from_dict(dict(d, coef=[1.0, 2.0]))


def test_feature_row_order_and_missing_signals():
    row = v7.feature_row(1.5, {'ew_hi': -0.6, 'blur_hilo_ew': 0.1, 'blur_slope_ew': None},
                         {'Ppk': 0.4, 'C4': 0.3, 'amp': 0.02}, 2.0)
    assert row[:3] == [1.5, -0.6, 0.1] and np.isnan(row[3]) and row[4:] == [0.4, 0.3, 0.02, 2.0]
    empty = v7.feature_row(0.0, {}, None, 0.0)
    assert all(np.isnan(empty[i]) for i in range(1, 7))


def test_probe_is_the_mean_of_standardised_linear_models():
    pytest.importorskip('torch')
    models = [dict(mu=np.array([1.0, 0.0], np.float32), sd=np.array([2.0, 1.0], np.float32),
                   w=np.array([1.0, -1.0], np.float32), b=np.array([0.5], np.float32)),
              dict(mu=np.zeros(2, np.float32), sd=np.ones(2, np.float32),
                   w=np.array([0.0, 2.0], np.float32), b=np.array([-1.0], np.float32))]
    first = (3 - 1) / 2 * 1 + (1 - 0) / 1 * -1 + 0.5
    second = 1 * 2 - 1
    assert v7.probe_scores(models, np.array([[3.0, 1.0]])) == pytest.approx([(first + second) / 2])


def test_research_pickle_maps_to_identical_scores(tmp_path, monkeypatch):
    pytest.importorskip('sklearn')
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fuse3 = types.ModuleType('fuse3')

    class Fusion:  # the research class: attributes cols, med, lo, hi, m
        pass

    Fusion.__module__, Fusion.__qualname__ = 'fuse3', 'Fusion'
    fuse3.Fusion = Fusion
    monkeypatch.setitem(sys.modules, 'fuse3', fuse3)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 8))
    X[:, 6] = np.exp(X[:, 6])
    y = (X[:, 0] + X[:, 7] > 0).astype(int)
    m = Fusion()
    m.cols = list(v7.COLS)
    Xt = X.copy()
    Xt[:, 6] = np.log(Xt[:, 6])
    m.med = np.median(Xt, 0)
    m.lo, m.hi = np.quantile(Xt, .01, 0), np.quantile(Xt, .99, 0)
    m.m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')).fit(
        np.clip(Xt, m.lo, m.hi)[:, m.cols], y)
    path = tmp_path / 'fusion.pkl'
    path.write_bytes(pickle.dumps(dict(model=m, t1=1.0, t5=0.5, cols=m.cols, names=list(v7.NAMES))))
    monkeypatch.delitem(sys.modules, 'fuse3')

    fusion, meta = v7.fusion_from_pickle(str(path))
    X[3, 2] = np.nan
    assert np.abs(fusion.score(X) - v7.research_score(meta, X)).max() < 1e-12
    assert meta['t1'] == 1.0


def test_pickle_with_foreign_class_is_refused(tmp_path):
    path = tmp_path / 'bad.pkl'
    path.write_bytes(pickle.dumps(dict(model=Path('x'))))
    with pytest.raises(pickle.UnpicklingError, match='unexpected class'):
        v7.fusion_from_pickle(str(path))


def test_thresholds_are_read(tmp_path):
    f = tmp_path / 't.json'
    f.write_text(json.dumps(dict(t1=2.5, t5=1.5, accounts=[])))
    assert v7.load_thresholds(str(f)) == (2.5, 1.5)
