import cv2
import numpy as np
import pytest

from ai_eve.data import clips as C
from ai_eve.data import video as V
from ai_eve.data.paths import Paths, expand, load_paths, resolve


def test_expand_substitutes_variables_and_home():
    env = dict(HOME='/u', AI_EVE_WORK='/scratch')
    assert expand('${AI_EVE_WORK}/v7', env) == '/scratch/v7'
    assert expand('~/x', env) == '/u/x'
    assert str(resolve('${AI_EVE_WORK}', env)) == '/scratch'
    with pytest.raises(ValueError, match='AI_EVE_DWPOSE is not set'):
        expand('${AI_EVE_DWPOSE}', env)


def test_paths_validation():
    good = dict(work_dir='${AI_EVE_WORK}', dwpose_dir='/m', wan_vae_dir='/v', dinov2_model='m', ffmpeg='ffmpeg')
    assert Paths.model_validate(good).work_dir == '${AI_EVE_WORK}'
    with pytest.raises(ValueError, match='only'):
        Paths.model_validate(dict(good, work_dir='${HOME}/work'))
    with pytest.raises(ValueError):
        Paths.model_validate(dict(good, extra='x'))
    with pytest.raises(ValueError):
        Paths.model_validate({k: v for k, v in good.items() if k != 'ffmpeg'})


def test_repository_paths_config_is_valid():
    assert load_paths().dinov2_model


def test_clip_list_and_key_parts():
    rows = C.parse_clip_list('slop11.acc_a.123\t/v/a.mp4\n\nlive11.acc_b.456\t/v/b.mp4\textra\n')
    assert rows == [('slop11.acc_a.123', '/v/a.mp4'), ('live11.acc_b.456', '/v/b.mp4')]
    assert (C.account(rows[0][0]), C.video_id(rows[0][0]), C.kind(rows[0][0]), C.kind('livek.x.1')) == \
        ('acc_a', '123', 'slop', 'livek')
    with pytest.raises(ValueError):
        C.parse_clip_list('only_a_key\n')


def test_tiktok_label_is_read_inside_the_item():
    assert C.label_in_page('{"x":1,"itemStruct":{"id":"1","aigcLabelType":"2"}}') is True
    assert C.label_in_page('{"itemStruct":{"id":"1","moderationAigcLabelType": 1}}') is True
    assert C.label_in_page('{"aigcLabelType":"2","itemStruct":{"id":"1"}}') is False
    assert C.label_in_page('no item here') is None


def test_page_label_reads_dump_files(tmp_path):
    (tmp_path / '123_https_-_x.dump').write_text('"itemStruct":{"aigcLabelType":"1"}')
    assert C.page_label(str(tmp_path), '123') is True
    assert C.page_label(str(tmp_path), '999') is None


def test_headline_split_matches_the_frozen_rule():
    keys = ['slop11.a.1', 'slop11.a.2', 'slop11.sec.3', 'live11.l.4', 'live11.l.5', 'live11.cal.6']
    labels = {'slop11.a.1': True, 'slop11.a.2': None, 'slop11.sec.3': True, 'live11.l.5': True}
    s = C.headline_split(keys, labels, secondary=['sec'], test_live=['l'])
    assert s.ai == ['slop11.a.1'] and s.ai_unlabelled == ['slop11.a.2'] and s.ai_secondary == ['slop11.sec.3']
    assert s.live == ['live11.l.4']


def write_video(path, fps, n, w=64, h=48):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
    for i in range(n):
        out.write(np.full((h, w, 3), i * 4 % 256, np.uint8))
    out.release()


def test_reader_halves_60_fps_and_resizes_to_even_height(tmp_path):
    f = tmp_path / 'a.avi'
    write_video(f, 60, 30)
    frames = V.read_frames(str(f), width=32)
    assert [i for i, _ in frames] == list(range(0, 30, 2))
    assert frames[0][1].shape == (24, 32, 3)
    assert len(V.read_frames(str(f), max_seconds=0.2)) == 6
    assert V.video_info(str(f))['fps_eff'] == pytest.approx(30)
    assert V.working_size(100, 50, None, 40) == (40, 80) and V.working_size(100, 50, None, 60) is None


def test_even_sampling_excludes_the_ends(tmp_path):
    assert V.even_indices(14, 12) == list(range(1, 13))
    f = tmp_path / 'b.avi'
    write_video(f, 30, 40)
    frames = V.sample_frames(str(f))
    assert len(frames) == 12
    assert V.sample_frames(str(f), count=60) is None
    span, fps, total = V.read_span(str(f), 35, 10)
    assert len(span) == 5 and total == 40 and fps == pytest.approx(30)


def test_window_pads_short_frames_and_crops_are_frame_major():
    from ai_eve.data import crops
    wide = np.zeros((540, 960, 3), np.uint8)
    wide[..., 0] = 255
    win = crops.window_540(wide)
    assert win.shape == (800, 448, 3) and win[400, 200, 2] == 255
    c = crops.clip_crops([np.full((960, 540, 3), i, np.uint8) for i in range(12)])
    assert c.shape == (60, 224, 224, 3) and c[4, 0, 0, 0] == 0 and c[5, 0, 0, 0] == 1



def test_batch_roles_are_read_from_the_list_directory(tmp_path):
    (tmp_path / 'keep.json').write_text('{"slop_secondary": ["sec"]}')
    (tmp_path / 'roles.json').write_text('{"test_live": ["a", "b"]}')
    assert C.load_batch_roles(str(tmp_path)) == (['sec'], ['a', 'b'])
