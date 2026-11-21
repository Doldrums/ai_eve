"""V-JEPA 2 features of the first 64 frames at 24 fps: token means of layers 12, 18 and the last."""

from __future__ import annotations

import subprocess

import numpy as np

MODEL = 'facebook/vjepa2-vitl-fpc64-256'
N_FRAMES, SIZE, FPS = 64, 256, 24
LAYERS = (12, 18)


def loop_frames(frames, n=N_FRAMES):
    """The first ``n`` frames, starting the clip again when it is shorter."""
    if len(frames) == 0:
        raise ValueError('no frames')
    return frames[np.arange(n) % len(frames)]


def read_clip(path, ffmpeg):
    """Centre square crop scaled to 256 px, uint8 RGB [64, 256, 256, 3]."""
    scale = f"fps={FPS},crop='min(iw,ih)':'min(iw,ih)',scale={SIZE}:{SIZE}"
    out = subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-vf', scale, '-frames:v', str(N_FRAMES),
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True)
    return loop_frames(np.frombuffer(out.stdout, np.uint8).reshape(-1, SIZE, SIZE, 3))


def load_vjepa(device='cuda'):
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    net = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device).eval()
    return net, AutoVideoProcessor.from_pretrained(MODEL)


def vjepa_feature(net, processor, frames, device='cuda'):
    """Feature [3, 1024] of the frames, or None when it is not finite."""
    import torch

    x = processor(list(frames), return_tensors='pt')['pixel_values_videos'].to(device, torch.bfloat16)
    with torch.no_grad():
        hidden = net(pixel_values_videos=x, output_hidden_states=True, skip_predictor=True).hidden_states
        feature = torch.stack([hidden[i][0].float().mean(0) for i in (*LAYERS, len(hidden) - 1)])
    feature = feature.cpu().numpy().astype(np.float32)
    return feature if np.isfinite(feature).all() else None
