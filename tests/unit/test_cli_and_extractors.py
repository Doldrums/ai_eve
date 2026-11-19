import numpy as np
import pytest

from ai_eve import cli
from ai_eve.features import dinov3, vjepa


@pytest.mark.parametrize('argv', [
    ['v73', 'lists', '--out', 'w/train.tsv'],
    ['v73', 'features', '--list', 'w/train.tsv'],
    ['v73', 'features', '--list', 'w/train.tsv', '--stages', 'dinov3,blur', '--part', '1', '--nparts', '4'],
    ['v73', 'train', '--list', 'w/train.tsv'],
    ['v73', 'score', '--model', 'm.pkl', '--list', 'clips.tsv', '--no-features'],
    ['latents', 'find', '--bank', 'b', '--sae', 's.pt', '--out', 'f.json'],
])
def test_readme_commands_parse(argv):
    args = cli.parser().parse_args(argv)
    assert callable(args.run)


def test_unknown_stage_is_rejected():
    with pytest.raises(SystemExit):
        cli.parser().parse_args(['v73', 'features', '--stages', 'resnet'])


def test_dinov3_pooling():
    sp = np.ones((2, 4, 3))
    pre = np.zeros((2, 5, 3))
    pre[:, 0] = 2
    out = dinov3.pool_intermediates([(sp, pre)] * 5)
    assert out.shape == (5, 6) and out[0].tolist() == [2, 2, 2, 1, 1, 1]


def test_vjepa_looping_and_pooling():
    frames = np.arange(3)[:, None, None, None] * np.ones((3, 2, 2, 3), np.uint8)
    assert vjepa.loop_frames(frames, 7)[:, 0, 0, 0].tolist() == [0, 1, 2, 0, 1, 2, 0]
    with pytest.raises(ValueError):
        vjepa.loop_frames(frames[:0])
    hs = [np.full((1, 4, 2), i, np.float32) for i in range(25)]
    assert vjepa.pool_layers(hs)[:, 0].tolist() == [12, 18, 24]


def test_mtv_joint_interpolation():
    from ai_eve.latents.mtv_bank import interpolate_missing

    raw = [np.zeros((24, 3), np.float32), None, np.full((24, 3), 2, np.float32)]
    joints, missing = interpolate_missing(raw)
    assert missing == 1 and np.allclose(joints[1], 1)
    with pytest.raises(RuntimeError):
        interpolate_missing([None, None])
