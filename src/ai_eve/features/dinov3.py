"""Frozen DINOv3-L features of the probe of version 7.3.

12 evenly spaced frames x 5 crops (``ai_eve.data.crops``); per crop the CLS token
and the patch-token mean of blocks 8, 12, 16, 20 and 24 (normed intermediates,
bfloat16 autocast); the clip feature is their mean over the 60 crops,
[5, 2048] float32. Version 7.3 uses rows 1 and 2 (blocks 12 and 16).
"""

from __future__ import annotations

import numpy as np

MODEL = 'vit_large_patch16_dinov3.lvd1689m'
BLOCKS = (7, 11, 15, 19, 23)                # zero-based: outputs of blocks 8, 12, 16, 20, 24
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pool_intermediates(intermediates) -> np.ndarray:
    """[(patch tokens [N, P, D], prefix tokens [N, p, D]), ...] -> [blocks, 2 D]: crop mean of [CLS, patch mean]."""
    return np.stack([np.concatenate([np.asarray(pre, np.float32)[:, 0], np.asarray(sp, np.float32).mean(1)], 1).mean(0)
                     for sp, pre in intermediates])


def load_dinov3(model: str = MODEL, device: str = 'cuda'):
    import timm

    return timm.create_model(model, pretrained=True, num_classes=0).to(device).eval()


def dinov3_feature(net, crops: np.ndarray, device: str = 'cuda') -> np.ndarray | None:
    """crops [60, 224, 224, 3] uint8 RGB -> float32 [5, 2048], or None when not finite."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        x = (torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float().div(255) - mean) / std
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            inter = net.forward_intermediates(x, indices=list(BLOCKS), return_prefix_tokens=True, norm=True,
                                              output_fmt='NLC', intermediates_only=True)
        feature = torch.stack([torch.cat([pre[:, 0], sp.mean(1)], 1).float().mean(0) for sp, pre in inter])
    feature = feature.cpu().numpy().astype(np.float32)
    return feature if np.isfinite(feature).all() else None
