import cv2
import numpy as np

from ai_eve.features import blur as B


def standing_pose(T, dx=0.0):
    """A person 200 px tall; arms and shins move sideways by ``dx`` px per frame."""
    kp = np.zeros((T, 23, 3))
    for t in range(T):
        x = 100 + dx * t
        pts = {5: (80, 60), 6: (120, 60), 11: (85, 130), 12: (115, 130),
               7: (x - 40, 90), 9: (x - 40, 130), 8: (x + 40, 90), 10: (x + 40, 130),
               13: (x - 20, 170), 15: (x - 20, 220), 14: (x + 20, 170), 16: (x + 20, 220)}
        for j, (px, py) in pts.items():
            kp[t, j] = (px, py, 0.9)
    return kp


def limb_frames(kp, blur_per_speed=0.0):
    frames = []
    for t in range(len(kp)):
        g = np.full((260, 220), 40, np.uint8)
        for a, b in B.LIMBS:
            cv2.line(g, tuple(int(v) for v in kp[t, a, :2]), tuple(int(v) for v in kp[t, b, :2]), 220, 7)
        k = 1 + 2 * int(blur_per_speed * (t % 4))
        frames.append(cv2.blur(g, (k, 1)).astype(np.float32))
    return frames


def test_body_scale_from_torso_and_missing_torso():
    kp = standing_pose(30)
    assert B.body_scale(kp) == 3 * 70
    kp[:15, 5, 2] = 0.1
    assert np.isnan(B.body_scale(kp))


def test_blur_stats_keys_and_sample_count():
    kp = standing_pose(30, dx=0.5)
    kp[:, :, 0] += (np.arange(30) % 4)[:, None] * 2.0             # alternate the speed so quartiles differ
    out = B.blur_stats(limb_frames(kp), kp, B.body_scale(kp))
    assert out['n_blur'] >= B.MIN_SAMPLES
    for key in ('ew_hi', 'ew_lo', 'blur_hilo_ew', 'blur_slope_ew', 'blur_corr_ew', 'lg_hi', 'limb_speed_p90'):
        assert np.isfinite(out[key]), key
    assert out['blur_hilo_ew'] == out['ew_hi'] - out['ew_lo']


def test_too_few_samples_give_only_the_count():
    kp = standing_pose(4)
    assert B.blur_stats(limb_frames(kp), kp, 210.0) == {'n_blur': 8}


def test_measure_blur_aligns_lengths_and_reports_missing_torso():
    kp = standing_pose(30, dx=0.5)
    frames = [f.astype(np.uint8) for f in limb_frames(kp)][:25]
    out = B.measure_blur(frames, dict(kp=kp, fps_eff=30.0))
    assert out['T'] == 25 and out['S'] == 210 and out['fps'] == 30.0 and (out['H'], out['W']) == (260, 220)
    kp[:, 11, 2] = 0
    assert B.measure_blur(frames, dict(kp=kp, fps_eff=30.0)) == {}


def test_spearman_handles_constant_input():
    assert B.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert np.isnan(B.spearman([5.0], [3.0]))                  # one sample: no rank spread
