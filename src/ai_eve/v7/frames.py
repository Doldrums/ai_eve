"""ResNet-50 and DINOv2-L features of the 60 crops of a clip."""

from __future__ import annotations

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DINO_LAYER = 12


def _normalise(crops: np.ndarray, device: str):
    import torch

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return ((torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255) - mean) / std


def load_resnets(weight_files: list[str], device: str = 'cuda') -> list:
    import torch
    import torchvision

    nets = []
    for path in weight_files:
        net = torchvision.models.resnet50()
        net.fc = torch.nn.Linear(2048, 1)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        nets.append(net.to(device).eval().to(memory_format=torch.channels_last))
    return nets


def resnet_score(nets: list, crops: np.ndarray, device: str = 'cuda') -> dict:
    """Mean logit over crops and models, and the mean per model."""
    import torch

    with torch.no_grad():
        x = _normalise(crops, device)
        with torch.autocast(device.split(':')[0], dtype=torch.bfloat16):
            z = torch.stack([n(x.contiguous(memory_format=torch.channels_last)).float().squeeze(1) for n in nets])
    return dict(s=float(z.mean()), per_model=[float(v) for v in z.mean(1)])


def load_dinov2(model: str, device: str = 'cuda'):
    from transformers import AutoModel

    return AutoModel.from_pretrained(model).to(device).eval().half()


def dinov2_feature(net, crops: np.ndarray, device: str = 'cuda') -> np.ndarray:
    """Crop mean of the CLS token and patch-token mean of hidden layer 12, as float16."""
    import torch

    with torch.no_grad():
        x = _normalise(crops, device).half()
        hs = net(pixel_values=x, output_hidden_states=True).hidden_states[DINO_LAYER]
        f = torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).float().mean(0)
    return f.cpu().numpy().astype(np.float16)
