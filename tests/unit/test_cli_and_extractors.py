import numpy as np
import pytest

from ai_eve import cli
from ai_eve.features import vjepa
from ai_eve.latents.mtv_bank import interpolate_missing


@pytest.mark.parametrize('argv', [
    ['v73', 'lists', '--out', 'w/train.tsv'],
    ['v73', 'features', '--list', 'w/train.tsv'],
    ['v73', 'features', '--list', 'w/train.tsv', '--part', '1', '--nparts', '4'],
    ['latents', 'sae'],
    ['latents', 'families'],
    ['latents', 'bank'],
])
def test_commands_parse(argv):
    assert callable(cli.parser().parse_args(argv).run)


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        cli.parser().parse_args(['v73', 'train'])


def test_vjepa_loops_short_clips():
    frames = np.arange(3)[:, None, None, None] * np.ones((3, 2, 2, 3), np.uint8)
    assert vjepa.loop_frames(frames, 7)[:, 0, 0, 0].tolist() == [0, 1, 2, 0, 1, 2, 0]
    with pytest.raises(ValueError):
        vjepa.loop_frames(frames[:0])


def test_missing_joints_are_interpolated():
    joints, missing = interpolate_missing([np.zeros((24, 3), np.float32), None, np.full((24, 3), 2, np.float32)])
    assert missing == 1 and np.allclose(joints[1], 1)
    with pytest.raises(RuntimeError):
        interpolate_missing([None, None])
