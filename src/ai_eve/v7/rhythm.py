"""VAE rhythm (arXiv 2611.21114, eq. 1 and sec. 3.1) with the frozen Wan 4x causal VAE.

A segment of 36 frames gives 24 windows of 13 frames shifted by one frame; each is
encoded and decoded and its per-frame reconstruction error fills ``E [24, 13]``.
Version 7: mode ``m23`` (x264 crf 23 at native fps), short side capped at 480,
segments at the start and the middle, Ppk, C4 and amp averaged over the two.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import cv2
import numpy as np

from ai_eve.data.video import frame_count, read_span

K, W = 24, 13
NEED = K + W - 1
SEGMENTS = ('0', 'mid')
PRE_ROLL = 12          # frames encoded before a middle segment and dropped after the re-encode
CAP = 480


def profile(E: np.ndarray) -> np.ndarray:
    """Phase residual r [K] of an error table E [K, W]."""
    kn, wn = E.shape
    total, count = np.zeros(kn + wn - 1), np.zeros(kn + wn - 1)
    for k in range(kn):
        for j in range(1, wn):
            total[k + j] += E[k, j]
            count[k + j] += 1
    eb = total / np.maximum(count, 1)
    r = np.array([sum(E[k, j] - eb[k + j] for j in range(1, wn)) for k in range(kn)])
    return r / ((wn - 1) * E.mean())


def scores(E: np.ndarray) -> dict:
    r = profile(E)
    n = len(r)
    x = r - r.mean()
    F = np.fft.rfft(x)
    P = np.abs(F) ** 2
    P[1:-1] *= 2
    tot = P[1:].sum() + 1e-30

    def comb(period):
        return sum(P[b] for b in range(1, n // 2 + 1) if (b * period) % n == 0) / tot

    Pz = np.abs(np.fft.rfft(x, 4 * n)) ** 2
    f = np.fft.rfftfreq(4 * n)
    band = (f >= 1 / 9.0) & (f <= 1 / 2.5)
    return dict(C4=float(comb(4)), C8=float(comb(8)), Ppk=float(4 * Pz[band].max() / (Pz[1:].sum() + 1e-30)),
                per_pk=1 / float(f[band][Pz[band].argmax()]), amp=float(np.sqrt((x ** 2).mean())),
                phase4=float(np.angle(F[n // 4])))


def aggregate(tables: list[np.ndarray]) -> dict | None:
    """Mean Ppk, C4, amp over the start and middle segments; None unless both exist."""
    if len(tables) != 2:
        return None
    xs = [scores(E) for E in tables]
    return {s: float(np.mean([x[s] for x in xs])) for s in ('Ppk', 'C4', 'amp')}


def segment_start(seg: str, total: int, pre: int) -> int:
    return max(0, total // 2 - NEED // 2 - pre) if seg == 'mid' else 0


def cap_size(h: int, w: int, cap: int = CAP) -> tuple[int, int]:
    """(w, h) with the short side at most ``cap``, both rounded to multiples of 16."""
    sc = min(1.0, cap / min(h, w))
    return max(16, int(round(w * sc / 16)) * 16), max(16, int(round(h * sc / 16)) * 16)


def resize_frames(frames: list[np.ndarray], cap: int = CAP) -> list[np.ndarray]:
    h, w = frames[0].shape[:2]
    size = cap_size(h, w, cap)
    if size == (w, h):
        return frames
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]


def reencode_crf23(frames: list[np.ndarray], fps: float, ffmpeg: str, tmp_root: str | None = None) -> list[np.ndarray]:
    """x264 crf 23 (preset medium, 4 threads, yuv420p) at native fps, decoded back with OpenCV."""
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory(dir=tmp_root) as d:
        out_path = os.path.join(d, 'x.mp4')
        cmd = [str(ffmpeg), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
               '-r', f'{fps:.4f}', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-pix_fmt', 'yuv420p',
               '-threads', '4', '-crf', '23', '-an', out_path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f'ffmpeg failed with code {proc.returncode}')
        cap, out = cv2.VideoCapture(out_path), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(f)
        cap.release()
    return out


def load_vae(vae_dir: str):
    import torch
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(str(vae_dir), torch_dtype=torch.float16).cuda().eval()
    torch.backends.cudnn.benchmark = True
    return vae


def scan(vae, frames: list[np.ndarray], batch: int = 2) -> np.ndarray:
    """Error table E [K, W] of 36 BGR frames (float16 VAE, MSE per output frame)."""
    import torch

    with torch.no_grad():
        x = torch.from_numpy(np.stack(frames[:NEED])[..., ::-1].copy()).cuda()
        x = x.permute(3, 0, 1, 2).float().div(127.5).sub(1.0)
        E = np.zeros((K, W), np.float64)
        for k0 in range(0, K, batch):
            xb = torch.stack([x[:, k:k + W] for k in range(k0, min(k0 + batch, K))]).to(torch.float16)
            y = vae.decode(vae.encode(xb).latent_dist.mode()).sample
            E[k0:k0 + len(xb)] = ((y.float() - xb.float()) ** 2).mean(dim=(1, 3, 4)).double().cpu().numpy()
    return E


def scan_segment(vae, path: str, seg: str, ffmpeg: str, tmp_root: str | None = None) -> tuple[dict | None, str | None]:
    """One m23 segment of a clip -> (dict(E, fps, n_frames, start, hw), None) or (None, reason)."""
    pre = PRE_ROLL if seg == 'mid' else 0
    start = segment_start(seg, frame_count(path), pre)
    frames, fps, total = read_span(path, start, NEED + pre)
    if len(frames) < NEED + pre:
        return None, f'short {len(frames)}'
    frames = reencode_crf23(resize_frames(frames), fps, ffmpeg, tmp_root)[pre:]
    if len(frames) < NEED:
        return None, f'short after encode {len(frames)}'
    E = scan(vae, frames)
    if not np.isfinite(E).all():
        return None, 'nan'
    return dict(E=E, fps=fps, n_frames=total, start=start, hw=np.array(frames[0].shape[:2])), None
