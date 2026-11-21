"""DINOv3-L features of 12 frames x 5 crops: CLS and patch mean of blocks 8, 12, 16, 20 and 24."""

from __future__ import annotations

import numpy as np

MODEL = 'vit_large_patch16_dinov3.lvd1689m'
BLOCKS = (7, 11, 15, 19, 23)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_dinov3(device='cuda'):
    import timm

    return timm.create_model(MODEL, pretrained=True, num_classes=0).to(device).eval()


def dinov3_feature(net, crops, device='cuda'):
    """Feature [5, 2048] of uint8 RGB crops, or None when it is not finite."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        x = (torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float().div(255) - mean) / std
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            intermediates = net.forward_intermediates(x, indices=list(BLOCKS), return_prefix_tokens=True, norm=True,
                                                      output_fmt='NLC', intermediates_only=True)
        feature = torch.stack([torch.cat([pre[:, 0], sp.mean(1)], 1).float().mean(0) for sp, pre in intermediates])
    feature = feature.cpu().numpy().astype(np.float32)
    return feature if np.isfinite(feature).all() else None
