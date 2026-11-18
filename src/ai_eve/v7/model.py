"""Version 7 fusion of a ResNet-50 frame score, a DINOv2-L probe, blur physics and VAE rhythm.

Feature row: det4, ew_hi, blur_hilo_ew, blur_slope_ew, Ppk, C4, amp, dino. The fusion
log-transforms amp, fills missing values with the training medians, clips to the
training 1-99 % range and applies a standardised logistic regression to the columns
(det4, dino, ew_hi, blur_hilo_ew, blur_slope_ew, Ppk, C4, amp); the score is its
decision function.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import numpy as np

NAMES = ('det4', 'ew_hi', 'blur_hilo_ew', 'blur_slope_ew', 'Ppk', 'C4', 'amp', 'dino')
COLS = (0, 7, 1, 2, 3, 4, 5, 6)
AMP = NAMES.index('amp')
AMP_FLOOR = 1e-4


def feature_row(det: float, blur: dict | None, rhythm: dict | None, dino: float) -> list[float]:
    """The 8 fusion inputs of one clip; a missing value is NaN."""
    blur, rhythm = blur or {}, rhythm or {}

    def get(d, key):
        return d.get(key) if d.get(key) is not None else np.nan

    return [det, get(blur, 'ew_hi'), get(blur, 'blur_hilo_ew'), get(blur, 'blur_slope_ew'),
            get(rhythm, 'Ppk'), get(rhythm, 'C4'), get(rhythm, 'amp'), float(dino)]


def _vector(values, n: int, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.shape != (n,):
        raise ValueError(f'{name}: expected {n} values, got shape {v.shape}')
    return v


@dataclass(frozen=True)
class Fusion:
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

    def to_dict(self) -> dict:
        return dict(names=list(NAMES), cols=list(self.cols), med=self.med.tolist(), lo=self.lo.tolist(),
                    hi=self.hi.tolist(), scaler_mean=self.mean.tolist(), scaler_scale=self.scale.tolist(),
                    coef=self.coef.tolist(), intercept=self.intercept)

    @classmethod
    def from_dict(cls, d: dict) -> 'Fusion':
        if list(d.get('names', NAMES)) != list(NAMES):
            raise ValueError(f'fusion column names differ: {d.get("names")}')
        cols = tuple(int(c) for c in d['cols'])
        n, m = len(NAMES), len(cols)
        return cls(cols=cols, med=_vector(d['med'], n, 'med'), lo=_vector(d['lo'], n, 'lo'),
                   hi=_vector(d['hi'], n, 'hi'), mean=_vector(d['scaler_mean'], m, 'scaler_mean'),
                   scale=_vector(d['scaler_scale'], m, 'scaler_scale'), coef=_vector(d['coef'], m, 'coef'),
                   intercept=float(d['intercept']))


def load_fusion(path: str) -> Fusion:
    with open(path, encoding='utf-8') as handle:
        return Fusion.from_dict(json.load(handle))


class _ResearchFusion:
    """Stand-in for ``fuse3.Fusion`` so the frozen pickle loads without the research code."""


class _MappingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('fuse3', 'Fusion'):
            return _ResearchFusion
        if module.split('.')[0] in ('sklearn', 'numpy', 'builtins', 'copyreg', '_codecs', 'collections'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'unexpected class in fusion pickle: {module}.{name}')


def fusion_from_pickle(path: str) -> tuple[Fusion, dict]:
    """(Fusion, metadata) from the research ``fusion_v7.pkl`` (needs scikit-learn)."""
    with open(path, 'rb') as handle:
        raw = _MappingUnpickler(handle).load()
    model = raw['model']
    scaler, logreg = model.m.steps[0][1], model.m.steps[1][1]
    if list(raw.get('names', NAMES)) != list(NAMES):
        raise ValueError('fusion pickle column layout differs from version 7')
    fusion = Fusion(cols=tuple(int(c) for c in model.cols), med=np.asarray(model.med, float),
                    lo=np.asarray(model.lo, float), hi=np.asarray(model.hi, float),
                    mean=np.asarray(scaler.mean_, float), scale=np.asarray(scaler.scale_, float),
                    coef=np.asarray(logreg.coef_[0], float), intercept=float(logreg.intercept_[0]))
    meta = {k: raw[k] for k in ('t1', 't5', 'n_live', 'n_slop') if k in raw}
    return fusion, dict(meta, sklearn_model=model)


def research_score(meta: dict, X) -> np.ndarray:
    """Scores of the unpickled research model itself (fuse3.Fusion.score)."""
    model = meta['sklearn_model']
    X = np.array(X, float).copy()
    X[:, AMP] = np.log(np.maximum(X[:, AMP], AMP_FLOOR))
    X = np.where(np.isfinite(X), X, model.med)
    return model.m.decision_function(np.clip(X, model.lo, model.hi)[:, model.cols])


def probe_scores(models: list[dict], X) -> np.ndarray:
    """Mean over the leave-one-account-out probes of ((X - mu) / sd) @ w + b (torch float32)."""
    import torch

    X = torch.as_tensor(np.asarray(X, np.float32))
    return np.mean([(((X - torch.as_tensor(m['mu'])) / torch.as_tensor(m['sd'])) @ torch.as_tensor(m['w'])
                     + torch.as_tensor(m['b'])).numpy() for m in models], 0)


def load_probe(path: str) -> list[dict]:
    """``probe_v7.pt``: dict(models=[dict(mu, sd, w, b)], layer_index=[3]) -> the models."""
    import torch

    raw = torch.load(path, map_location='cpu', weights_only=True)
    if list(raw.get('layer_index', [3])) != [3]:
        raise ValueError(f'probe expects layer index [3] (layer 12), got {raw.get("layer_index")}')
    return raw['models']


def load_thresholds(path: str) -> tuple[float, float]:
    with open(path, encoding='utf-8') as handle:
        th = json.load(handle)
    return float(th['t1']), float(th['t5'])
