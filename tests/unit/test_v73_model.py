from types import SimpleNamespace

import numpy as np

from ai_eve.models import v73

CFG = SimpleNamespace(probe_c=0.01, fusion_c=0.3, max_iter=500, outer_folds=3, inner_folds=2, seed=0,
                      bootstrap_rounds=20, bootstrap_seed=0, bootstrap_percentile=0.9)


class Lookup(dict):

    def has(self, key):
        return key in self


def table(n=90):
    rng = np.random.default_rng(0)
    rows = [(f'c{i}', f'/v/{i}.mp4', i % 2, f'acc{i % 15}', 'our live' if i % 4 < 2 else 'ext d') for i in range(n)]
    probe = Lookup({r[0]: rng.normal(size=5) + r[2] for r in rows})
    blur = Lookup({r[0]: [np.nan, 0.0, 1.0] if i % 7 == 0 else list(rng.normal(size=3) + r[2])
                   for i, r in enumerate(rows)})
    latents = Lookup({r[0]: rng.normal(size=2) + 0.5 * r[2] for r in rows})
    props = {r[0]: dict(W=720, H=1280, dur=10 + i % 5, torso_frac=0.1 + 0.01 * (i % 4)) for i, r in enumerate(rows)}
    assert v73.usable(rows, probe, latents, props) == rows
    return v73.assemble(rows, probe, blur, latents, props, ['720x1280'])


def test_source_family_pools_our_sources():
    assert v73.source_family('our drivers') == 'our' and v73.source_family('ext genbuster') == 'ext genbuster'


def test_build_freeze_load_and_score(tmp_path):
    tab = table()
    assert tab.probe_x.shape == (90, 5) and len(tab.blocks) == 2
    model, oof = v73.build(tab, CFG, np.array([3, 9]), '7.3')
    assert model['families'] == {'mtv': [3, 9]} and model['T1'] >= model['T5'] and len(oof) == 90
    sha = v73.freeze(model, tab, oof, tmp_path)
    assert (tmp_path / 'model_v73.pkl.sha256').read_text().startswith(sha)
    assert 'thresholds T1' in (tmp_path / 'SUMMARY.txt').read_text()
    back, sha_back = v73.load_frozen(tmp_path / 'model_v73.pkl')
    assert sha_back == sha
    scores = v73.score(back, tab.probe_x[:2], np.full((2, 3), np.nan), tab.blocks[1][:2])
    assert np.isfinite(scores).all()


def test_verdicts():
    assert v73.verdict([3.0, 2.0, 0.0], 2.5, 1.5) == ['AI (1 %)', 'AI (5 %)', 'not flagged']
