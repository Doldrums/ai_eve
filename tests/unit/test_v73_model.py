from types import SimpleNamespace

import numpy as np
import pytest

from ai_eve.models import v73

MODEL_CFG = SimpleNamespace(probe_c=0.01, fusion_c=0.3, max_iter=500, outer_folds=3, inner_folds=2, seed=0,
                            impute='live', blocks=['blur', 'lat_mtv'], bootstrap_rounds=20, bootstrap_seed=0,
                            bootstrap_percentile=0.9)


class Lookup:
    def __init__(self, values):
        self.values = values

    def has(self, key):
        return key in self.values

    def get(self, key):
        return self.values[key]

    def __contains__(self, key):
        return key in self.values


def table(n=90):
    rng = np.random.default_rng(0)
    rows = [(f'c{i}', f'/v/{i}.mp4', i % 2, f'acc{i % 15}', 'our live' if i % 4 < 2 else 'ext d') for i in range(n)]
    y = np.array([r[2] for r in rows])
    probe = Lookup({r[0]: rng.normal(size=5) + r[2] for r in rows})
    blur = Lookup({r[0]: [np.nan, 0.0, 1.0] if i % 7 == 0 else list(rng.normal(size=3) + r[2])
                   for i, r in enumerate(rows)})
    lat = Lookup({r[0]: rng.normal(size=2) + 0.5 * r[2] for r in rows})
    props = {r[0]: dict(W=720, H=1280, dur=10 + i % 5, torso_frac=0.1 + 0.01 * (i % 4)) for i, r in enumerate(rows)}
    assert v73.usable(rows, probe, lat, props) == rows
    return v73.assemble(rows, probe, dict(blur=blur, lat_mtv=lat), props, ['720x1280']), y


def test_source_family_pools_our_sources():
    assert v73.source_family('our drivers') == 'our' and v73.source_family('ext genbuster') == 'ext genbuster'


def test_build_freeze_load_and_score(tmp_path):
    tab, y = table()
    assert (tab.y == y).all() and tab.probe_x.shape == (90, 5)
    model, oof = v73.build(tab, MODEL_CFG, {'mtv': np.array([3, 9])})
    assert model['families'] == {'mtv': [3, 9]} and model['T1'] >= model['T5']
    sha = v73.freeze(model, tab, oof, tmp_path)
    assert (tmp_path / 'model_v73.pkl.sha256').read_text().startswith(sha)
    assert 'thresholds T1' in (tmp_path / 'SUMMARY.txt').read_text()
    back, sha2 = v73.load_frozen(tmp_path / 'model_v73.pkl', sha[:8])
    assert sha2 == sha
    with pytest.raises(ValueError):
        v73.load_frozen(tmp_path / 'model_v73.pkl', '0000')
    blocks = dict(blur=np.full((2, 3), np.nan), lat_mtv=tab.blocks['lat_mtv'][:2])
    scores = v73.score(back, tab.probe_x[:2], blocks)
    assert np.isfinite(scores).all()
    assert v73.verdict([back['T1'] + 1, back['T5'] + 1e-9, back['T5'] - 1], back['T1'], back['T5']) \
        in (['AI (1 %)', 'AI (5 %)', 'not flagged'], ['AI (1 %)', 'AI (1 %)', 'not flagged'])
