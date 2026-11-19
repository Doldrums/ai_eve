"""Frozen V-JEPA 2 video features of the probe of version 7.3.

64 frames at 24 fps from the start of the clip (2.7 s; shorter clips are looped),
centre-cropped square and scaled to 256 px; the clip feature is the mean of all
patch tokens at encoder layers 12, 18 and the last one, [3, 1024] float32.
"""

from __future__ import annotations

import subprocess

import numpy as np

MODEL = 'facebook/vjepa2-vitl-fpc64-256'
N_FRAMES, SIZE, FPS = 64, 256, 24
LAYERS = (12, 18)                            # plus the last hidden state


def loop_frames(frames: np.ndarray, n: int = N_FRAMES) -> np.ndarray:
    """The first ``n`` frames, repeating the clip from its start when it is shorter."""
    if len(frames) == 0:
        raise ValueError('no frames')
    return frames[np.arange(n) % len(frames)]


def read_clip(path: str, ffmpeg: str) -> np.ndarray:
    """[64, 256, 256, 3] uint8 RGB: 24 fps, centre square crop, scaled (ffmpeg)."""
    vf = f"fps={FPS},crop='min(iw,ih)':'min(iw,ih)',scale={SIZE}:{SIZE}"
    out = subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-vf', vf, '-frames:v', str(N_FRAMES),
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True)
    return loop_frames(np.frombuffer(out.stdout, np.uint8).reshape(-1, SIZE, SIZE, 3))


def pool_layers(hidden_states) -> np.ndarray:
    """Hidden states [(1, tokens, D), ...] -> [3, D]: token mean of layers 12, 18 and the last."""
    picks = list(LAYERS) + [len(hidden_states) - 1]
    return np.stack([np.asarray(hidden_states[i], np.float32)[0].mean(0) for i in picks])


def load_vjepa(model: str = MODEL, device: str = 'cuda'):
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    net = AutoModel.from_pretrained(model, torch_dtype=torch.bfloat16).to(device).eval()
    return net, AutoVideoProcessor.from_pretrained(model)


def vjepa_feature(net, processor, frames: np.ndarray, device: str = 'cuda') -> np.ndarray | None:
    """frames [64, 256, 256, 3] uint8 RGB -> float32 [3, 1024], or None when not finite."""
    import torch

    x = processor(list(frames), return_tensors='pt')['pixel_values_videos'].to(device, torch.bfloat16)
    with torch.no_grad():
        hs = net(pixel_values_videos=x, output_hidden_states=True, skip_predictor=True).hidden_states
        feature = torch.stack([hs[i][0].float().mean(0) for i in list(LAYERS) + [len(hs) - 1]])
    feature = feature.cpu().numpy().astype(np.float32)
    return feature if np.isfinite(feature).all() else None
