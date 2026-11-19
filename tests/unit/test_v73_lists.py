import json
from pathlib import Path

from ai_eve.models import v73_lists as L

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'v73' / 'sources.json'


def sources():
    data = json.loads(FIXTURE.read_text(encoding='utf-8'))
    return L.Sources(data['items'], data['votes'], data['pairs'], data['test_rows'], data['external'])


def build():
    return L.build_rows(sources(), ['nodance', 'bad', 'wrongclass'], 5, {'extset': 2}, 3)


def test_rejected_and_test_account_clips_are_left_out():
    keys = [r[0] for r in build()]
    assert 'acc_a.7000000000000000002' not in keys          # nodance vote
    assert 'live_d.7000000000000000005' not in keys         # bad vote
    assert 'live_t.7000000000000000006' not in keys         # account of a frozen test
    assert 'feed.only' not in keys
    assert {'acc_a.7000000000000000001', 'acc_b.7000000000000000003', 'live_c.7000000000000000004',
            'trend_x.7000000000000000007'} <= set(keys)


def test_sources_labels_and_external_caps():
    rows = {r[0]: r for r in build()}
    assert rows['acc_b.7000000000000000003'][2::2] == (1, 'our AI (approved)')
    assert rows['trend_x.7000000000000000007'][4] == 'our trend corpus'
    assert rows['C.gen.t.song.7000000000000000004__s1'][4] == 'our copy pairs'
    assert rows['D.t.song.7000000000000000004'][4] == 'our drivers'
    ext = [r for r in rows.values() if r[4] == 'ext extset']
    assert sum(r[2] for r in ext) == 2 and sum(1 - r[2] for r in ext) == 2   # one per generator, live capped


def test_shared_video_id_puts_clips_in_one_group():
    rows = {r[0]: r for r in build()}
    linked = {rows[k][3] for k in ('live_c.7000000000000000004', 'C.gen.t.song.7000000000000000004__s1',
                                   'D.t.song.7000000000000000004')}
    assert len(linked) == 1
    assert rows['acc_a.7000000000000000001'][3] != rows['acc_b.7000000000000000003'][3]


def test_build_is_deterministic_and_list_round_trips(tmp_path):
    rows = build()
    assert rows == build()
    L.write_list(rows, tmp_path / 'train.tsv')
    back = L.read_list(tmp_path / 'train.tsv')
    assert [r[0] for r in back] == [r[0] for r in rows] and back[0][2] == str(rows[0][2])


def test_stable_hash_is_md5_prefix():
    assert L.stable_hash('abc') == int('900150983cd24fb0d6963f7d28e17f72'[:8], 16)
