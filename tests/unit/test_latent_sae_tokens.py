import numpy as np
import pytest

from ai_eve.latents import tokens as T


def test_token_selection_is_seeded_by_key_and_favours_motion():
    motion = np.r_[np.zeros(300), np.ones(100)]
    a = T.select_tokens(motion, 64, 'clip.1')
    assert np.array_equal(a, T.select_tokens(motion, 64, 'clip.1'))
    assert len(a) == 64 and len(np.unique(a)) == 64 and np.all(np.diff(a) > 0)
    assert (motion[a] == 1).mean() > 0.3
    assert not np.array_equal(a, T.select_tokens(motion, 64, 'clip.2'))


def test_labels_and_latent_frame_motion():
    lab = T.token_labels(np.array([0, 7, 13]), np.arange(20.0), 2, 3)
    assert lab.tolist() == [[0, 0, 0, 0], [1, 0, 1, 7], [2, 0, 1, 13]]
    gray = np.stack([np.full((4, 4), i, np.uint8) for i in range(9)])
    maps = T.latent_frame_motion(gray)
    assert len(maps) == 3 and all(np.all(m == 1) for m in maps)


def test_bank_files_filter_kinds_and_approval(tmp_path):
    for name in ('ai__a.npz', 'ai__b.npz', 'live__c.npz', 'drv__d.npz', 'other__e.npz', '_clipfeat_ext.npz'):
        (tmp_path / name).touch()
    names = [p.name for p in T.bank_files(tmp_path, approved={'a', 'c'})]
    assert names == ['ai__a.npz', 'drv__d.npz', 'live__c.npz']
    assert T.kind_key(tmp_path / 'copy__x__y.npz') == ('copy', 'x__y')
    assert [p.name for p in T.bank_files(tmp_path, listing=['live__c.npz'])] == ['live__c.npz']


def test_record_round_trip_and_block_choice(tmp_path):
    tok = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    lab = np.array([[0, 1, 2, 0.5]] * 3, np.float32)
    T.write_record(tmp_path / 'ai__k.npz', tok, lab, (1, 2, 4), [28, 36], vq_loss=0.1)
    rec = np.load(tmp_path / 'ai__k.npz')
    assert rec['tok'].dtype == np.float16
    assert np.array_equal(T.block_tokens(rec, 36), tok[1])
    assert T.normalised_labels(rec)[0].tolist() == [0, 0.5, 0.5, 0.5]


def test_approved_keys():
    items = [dict(id='a', set='ai'), dict(id='b', set='live'), dict(id='c', set='live'), dict(id='d', set='trend')]
    votes = {'a': {'r': {'label': 'ai'}}, 'b': {'r': {'label': 'bad'}}, 'd': {'r': {'label': 'ai'}}}
    assert T.approved_keys(items, votes, ['bad']) == {'a'}


def test_sae_trains_on_cpu_and_round_trips(tmp_path):
    torch = pytest.importorskip('torch')
    from ai_eve.latents import sae as S

    rng = np.random.default_rng(0)
    raw = rng.normal(size=(512, 16)).astype(np.float32) * 3 + 1
    mu, sd = S.standardisation(raw)
    model = S.train_sae((raw - mu) / sd, 32, 4, 60, 64, 1e-2, seed=0, device='cpu')
    norms = model.dec.weight.data.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    x, idx, val = S.topk_codes(model, raw[:10], mu, sd, 'cpu')
    assert idx.shape == (10, 4) and (val >= 0).all() and x.shape == (10, 16)
    dense = S.dense_codes(model, raw[:10], mu, sd, 'cpu')
    assert ((dense > 0).sum(1) <= 4).all()
    S.save_sae(tmp_path / 'sae.pt', model, mu, sd)
    back, mu2, _ = S.load_sae(tmp_path / 'sae.pt', 4, 'cpu')
    assert np.array_equal(mu2, mu)
    assert np.array_equal(S.topk_codes(back, raw[:10], mu, sd, 'cpu')[1], idx)
