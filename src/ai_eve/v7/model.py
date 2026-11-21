"""Fusion of the frame scores, blur statistics and VAE rhythm of version 7."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

NAMES = ('resnet', 'ew_hi', 'blur_hilo_ew', 'blur_slope_ew', 'Ppk', 'C4', 'amp', 'dino')
AMP = NAMES.index('amp')
AMP_FLOOR = 1e-4


def feature_row(resnet: float, blur: dict | None, rhythm: dict | None, dino: float) -> list[float]:
    """The fusion inputs of one clip in NAMES order, NaN where a signal is missing."""
    values = {**(blur or {}), **(rhythm or {}), 'resnet': resnet, 'dino': float(dino)}
    return [np.nan if values.get(name) is None else values[name] for name in NAMES]


def vector(values, n: int, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.shape != (n,):
        raise ValueError(f'{name}: expected {n} values, got shape {v.shape}')
    return v


@dataclass(frozen=True)
class Fusion:
    """Median fill, 1-99 % clipping and a standardised logistic regression on selected columns."""
    cols: tuple[int, ...]
    med: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def transform(self, X) -> np.ndarray:
        X = np.array(X, float).copy()
        X[:, AMP] = np.log(np.maximum(X[:, AMP], AMP_FLOOR))
        X = np.where(np.isfinite(X), X, self.med)
        return np.clip(X, self.lo, self.hi)[:, list(self.cols)]

    def score(self, X) -> np.ndarray:
        return ((self.transform(X) - self.mean) / self.scale) @ self.coef + self.intercept

    @classmethod
    def from_dict(cls, d: dict) -> 'Fusion':
        if list(d['names']) != list(NAMES):
            raise ValueError(f'fusion column names differ: {d["names"]}')
        cols = tuple(int(c) for c in d['cols'])
        n, m = len(NAMES), len(cols)
        return cls(cols=cols, med=vector(d['med'], n, 'med'), lo=vector(d['lo'], n, 'lo'),
                   hi=vector(d['hi'], n, 'hi'), mean=vector(d['scaler_mean'], m, 'scaler_mean'),
                   scale=vector(d['scaler_scale'], m, 'scaler_scale'), coef=vector(d['coef'], m, 'coef'),
                   intercept=float(d['intercept']))


def load_fusion(path: str) -> Fusion:
    with open(path, encoding='utf-8') as handle:
        return Fusion.from_dict(json.load(handle))


def probe_scores(models: list[dict], X) -> np.ndarray:
    """Mean logit of the linear probes on standardised features."""
    import torch

    X = torch.as_tensor(np.asarray(X, np.float32))
    logits = [((X - torch.as_tensor(m['mu'])) / torch.as_tensor(m['sd'])) @ torch.as_tensor(m['w'])
              + torch.as_tensor(m['b']) for m in models]
    return np.mean([z.numpy() for z in logits], 0)


def load_probe(path: str) -> list[dict]:
    import torch

    return torch.load(path, map_location='cpu', weights_only=True)['models']


def load_thresholds(path: str) -> tuple[float, float]:
    with open(path, encoding='utf-8') as handle:
        th = json.load(handle)
    return float(th['t1']), float(th['t5'])
