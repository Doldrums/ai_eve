"""Motion blur against limb speed (pure functions of gray frames and a DWPose track).

For every limb (forearms, shins) and frame, an intensity profile is sampled across
the limb; its edge width ``ew`` should grow with the limb's speed across its own
axis when the blur comes from a camera exposure. The statistics compare the
fastest and slowest quarter of the samples.
"""

from __future__ import annotations

import cv2
import numpy as np

LIMBS = ((7, 9), (8, 10), (13, 15), (14, 16))      # elbow-wrist, knee-ankle (COCO order)
TORSO = (5, 6, 11, 12)
CONF = 0.3
N_ALONG, N_ACROSS = 32, 25
MIN_SAMPLES = 40
MIN_TORSO_FRAMES = 20
MIN_SCALE = 40.0


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan


def body_scale(kp: np.ndarray) -> float:
    """Three times the median shoulder-to-hip distance in pixels (at least 40);
    NaN when fewer than 20 frames show the whole torso."""
    ok = (kp[:, list(TORSO), 2] > CONF).all(1)
    if ok.sum() < MIN_TORSO_FRAMES:
        return float('nan')
    sh = kp[ok][:, [5, 6], :2].mean(1)
    hip = kp[ok][:, [11, 12], :2].mean(1)
    return float(max(3 * np.median(np.linalg.norm(sh - hip, axis=1)), MIN_SCALE))


def _limb_sample(g: np.ndarray, kp: np.ndarray, t: int, a: int, b: int, scale: float):
    """(speed across the limb in sampling steps, edge width, log gradient energy, speed / scale)."""
    half = 0.06 * scale
    step = 2 * half / (N_ACROSS - 1)
    A, B = kp[t, a, :2], kp[t, b, :2]
    d = B - A
    length = np.linalg.norm(d)
    if length < 0.08 * scale:
        return None
    e = d / length
    n = np.array([-e[1], e[0]])

    def point(tt):
        return kp[tt, a, :2] + 0.8 * (kp[tt, b, :2] - kp[tt, a, :2])

    v = (point(t + 1) - point(t - 1)) / 2
    s = np.linspace(0.45, 1.05, N_ALONG) * length
    o = np.linspace(-half, half, N_ACROSS)
    ones_c, ones_a = np.ones(N_ACROSS), np.ones(N_ALONG)
    mx = (A[0] + np.outer(ones_c, s) * e[0] + np.outer(o, ones_a) * n[0]).astype(np.float32)
    my = (A[1] + np.outer(ones_c, s) * e[1] + np.outer(o, ones_a) * n[1]).astype(np.float32)
    if mx.min() < 1 or my.min() < 1 or mx.max() > g.shape[1] - 2 or my.max() > g.shape[0] - 2:
        return None
    P = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
    dy = np.diff(P, axis=0)
    rng = P.max(0) - P.min(0)
    okc = rng > 12
    if okc.sum() < 8:
        return None
    ew = float(np.median(np.abs(dy).max(0)[okc] / rng[okc]))
    lg = float(np.log((dy ** 2).mean() / step ** 2 + 1e-3))
    return abs(float(v @ n)) / step, ew, lg, float(np.linalg.norm(v)) / scale


def blur_stats(gray_frames: list[np.ndarray], kp: np.ndarray, scale: float) -> dict:
    """gray_frames: float32 gray frames; kp [T, 23, 3] (x, y, score); scale = body_scale(kp).

    Keys: n_blur always; with at least 40 samples also ew_lo, ew_hi, blur_hilo_ew,
    blur_slope_ew, blur_corr_ew, the same for ``lg``, blur_x_p90, limb_speed_p90."""
    T = len(gray_frames)
    X, EW, LG, SPD = [], [], [], []
    for a, b in LIMBS:
        for t in range(1, T - 1):
            if not ((kp[t - 1:t + 2, a, 2] > CONF).all() and (kp[t - 1:t + 2, b, 2] > CONF).all()):
                continue
            sample = _limb_sample(gray_frames[t], kp, t, a, b, scale)
            if sample is None:
                continue
            X.append(sample[0]); EW.append(sample[1]); LG.append(sample[2]); SPD.append(sample[3])
    out = dict(n_blur=len(X))
    if len(X) < MIN_SAMPLES:
        return out
    X, EW, LG = np.array(X), np.log(np.array(EW) + 1e-4), np.array(LG)
    q1, q3 = np.quantile(X, [0.25, 0.75])
    lo, hi = X <= q1, X >= q3
    for name, Y in (('ew', EW), ('lg', LG)):
        slope = np.polyfit(X, Y, 1)[0] if X.std() > 1e-6 else np.nan
        out.update({f'blur_corr_{name}': spearman(X, Y), f'blur_slope_{name}': float(slope),
                    f'blur_hilo_{name}': float(Y[hi].mean() - Y[lo].mean()),
                    f'{name}_lo': float(Y[lo].mean()), f'{name}_hi': float(Y[hi].mean())})
    out.update(blur_x_p90=float(np.quantile(X, 0.9)), limb_speed_p90=float(np.quantile(SPD, 0.9)))
    return out


def measure_blur(gray_frames: list[np.ndarray], pose: dict) -> dict:
    """Blur record of one clip from uint8 gray working frames and its pose track.

    Returns {} when the torso is visible in fewer than 20 frames (the clip has no
    blur measurement), else S, T, fps, H, W and the blur_stats keys."""
    kp = np.asarray(pose['kp'], dtype=np.float64).copy()
    T = min(len(gray_frames), len(kp))
    frames, kp = gray_frames[:T], kp[:T]
    scale = body_scale(kp)
    if not np.isfinite(scale):
        return {}
    out = dict(S=scale, T=T, fps=float(pose['fps_eff']), H=frames[0].shape[0], W=frames[0].shape[1])
    out.update(blur_stats([f.astype(np.float32) for f in frames], kp, scale))
    return out
