import json
from pathlib import Path
from types import SimpleNamespace

from ai_eve.models import v73_lists as L

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'v73' / 'sources.json'
CFG = SimpleNamespace(rejecting_labels=['nodance', 'bad', 'wrongclass'], trend_buckets=5,
                      external_caps={'extset': 2}, external_buckets=3)


def sources():
    data = json.loads(FIXTURE.read_text(encoding='utf-8'))
    return L.Sources(data['clips'], data['votes'], data['pairs'], data['held_out'], data['external'])


def rows():
    return {r[0]: r for r in L.build_rows(sources(), CFG)}


def test_rejected_and_held_out_clips_are_left_out():
    keys = set(rows())
    assert not keys & {'acc_a.7000000000000000002', 'live_d.7000000000000000005',
                       'live_t.7000000000000000006', 'feed.only'}
    assert {'acc_a.7000000000000000001', 'acc_b.7000000000000000003', 'live_c.7000000000000000004',
            'trend_x.7000000000000000007'} <= keys


def test_sources_labels_and_external_caps():
    by_key = rows()
    assert by_key['acc_b.7000000000000000003'][2::2] == (1, 'our AI (approved)')
    assert by_key['trend_x.7000000000000000007'][4] == 'our trend corpus'
    assert by_key['C.gen.t.song.7000000000000000004__s1'][4] == 'our copy pairs'
    assert by_key['D.t.song.7000000000000000004'][4] == 'our drivers'
    external = [r for r in by_key.values() if r[4] == 'ext extset']
    assert sum(r[2] for r in external) == 2 and sum(1 - r[2] for r in external) == 2


def test_shared_video_id_puts_clips_in_one_group():
    by_key = rows()
    linked = {by_key[k][3] for k in ('live_c.7000000000000000004', 'C.gen.t.song.7000000000000000004__s1',
                                     'D.t.song.7000000000000000004')}
    assert len(linked) == 1
    assert by_key['acc_a.7000000000000000001'][3] != by_key['acc_b.7000000000000000003'][3]


def test_list_round_trips(tmp_path):
    built = L.build_rows(sources(), CFG)
    assert built == L.build_rows(sources(), CFG)
    L.write_list(built, tmp_path / 'train.tsv')
    back = L.read_list(tmp_path / 'train.tsv')
    assert [r[0] for r in back] == [r[0] for r in built] and back[0][2] == str(built[0][2])


def test_approved_keys_follow_the_votes():
    assert L.approved_keys(sources(), CFG.rejecting_labels) == {'acc_a.7000000000000000001',
                                                                 'acc_b.7000000000000000003'}
