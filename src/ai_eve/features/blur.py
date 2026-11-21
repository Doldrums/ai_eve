"""Motion blur across the limbs against limb speed, from gray frames and a pose track."""

from __future__ import annotations

import cv2
import numpy as np

LIMBS = ((7, 9), (8, 10), (13, 15), (14, 16))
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
    """Three median shoulder-to-hip lengths (at least 40 px); NaN with fewer than 20 torso frames."""
    ok = (kp[:, list(TORSO), 2] > CONF).all(1)
    if ok.sum() < MIN_TORSO_FRAMES:
        return float('nan')
    shoulders = kp[ok][:, [5, 6], :2].mean(1)
    hips = kp[ok][:, [11, 12], :2].mean(1)
    return float(max(3 * np.median(np.linalg.norm(shoulders - hips, axis=1)), MIN_SCALE))


def limb_point(kp: np.ndarray, t: int, a: int, b: int) -> np.ndarray:
    return kp[t, a, :2] + 0.8 * (kp[t, b, :2] - kp[t, a, :2])


def limb_sample(g: np.ndarray, kp: np.ndarray, t: int, a: int, b: int, scale: float):
    """Speed across the limb in sampling steps, edge width, log gradient energy and speed per scale."""
    half = 0.06 * scale
    step = 2 * half / (N_ACROSS - 1)
    start = kp[t, a, :2]
    d = kp[t, b, :2] - start
    length = np.linalg.norm(d)
    if length < 0.08 * scale:
        return None
    e = d / length
    n = np.array([-e[1], e[0]])
    v = (limb_point(kp, t + 1, a, b) - limb_point(kp, t - 1, a, b)) / 2
    along = np.outer(np.ones(N_ACROSS), np.linspace(0.45, 1.05, N_ALONG) * length)
    across = np.outer(np.linspace(-half, half, N_ACROSS), np.ones(N_ALONG))
    mx = (start[0] + along * e[0] + across * n[0]).astype(np.float32)
    my = (start[1] + along * e[1] + across * n[1]).astype(np.float32)
    if mx.min() < 1 or my.min() < 1 or mx.max() > g.shape[1] - 2 or my.max() > g.shape[0] - 2:
        return None
    profile = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
    dy = np.diff(profile, axis=0)
    rng = profile.max(0) - profile.min(0)
    ok = rng > 12
    if ok.sum() < 8:
        return None
    ew = float(np.median(np.abs(dy).max(0)[ok] / rng[ok]))
    lg = float(np.log((dy ** 2).mean() / step ** 2 + 1e-3))
    return abs(float(v @ n)) / step, ew, lg, float(np.linalg.norm(v)) / scale


def limb_samples(gray_frames: list[np.ndarray], kp: np.ndarray, scale: float) -> list[tuple]:
    samples = []
    for a, b in LIMBS:
        for t in range(1, len(gray_frames) - 1):
            if (kp[t - 1:t + 2, a, 2] > CONF).all() and (kp[t - 1:t + 2, b, 2] > CONF).all():
                sample = limb_sample(gray_frames[t], kp, t, a, b, scale)
                if sample is not None:
                    samples.append(sample)
    return samples


def blur_stats(gray_frames: list[np.ndarray], kp: np.ndarray, scale: float) -> dict:
    """Edge width and gradient energy of the fastest against the slowest quarter of limb samples."""
    samples = limb_samples(gray_frames, kp, scale)
    out = dict(n_blur=len(samples))
    if len(samples) < MIN_SAMPLES:
        return out
    X, EW, LG, SPD = (np.array(c) for c in zip(*samples))
    EW = np.log(EW + 1e-4)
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
    """Blur record of a clip from uint8 gray frames and its pose; empty without a visible torso."""
    kp = np.asarray(pose['kp'], dtype=np.float64).copy()
    T = min(len(gray_frames), len(kp))
    frames, kp = gray_frames[:T], kp[:T]
    scale = body_scale(kp)
    if not np.isfinite(scale):
        return {}
    out = dict(S=scale, T=T, fps=float(pose['fps_eff']), H=frames[0].shape[0], W=frames[0].shape[1])
    out.update(blur_stats([f.astype(np.float32) for f in frames], kp, scale))
    return out
