"""Validated configuration of the version 7.3 detector (configs/v73.yaml).

Paths stay templates such as ``${AI_EVE_RUNS}/base/feat_dv3`` after validation and
are expanded by :func:`expand` only when a stage reads them, so a stage never needs
the environment of another one.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_VAR = re.compile(r'\$\{([^}]*)\}')
_NAME = re.compile(r'AI_EVE_[A-Z0-9_]+')


def _check_template(value):
    for name in _VAR.findall(value):
        if not _NAME.fullmatch(name):
            raise ValueError(f'only ${{AI_EVE_*}} variables may appear in paths, got ${{{name}}}')
    if '$' in _VAR.sub('', value):
        raise ValueError(f'malformed variable reference in {value!r}')
    return value


def expand(template, environ=None):
    """Expand ${AI_EVE_*} in a path template; an unset variable is an error."""
    env = os.environ if environ is None else environ

    def value(match):
        name = match.group(1)
        if not env.get(name):
            raise KeyError(f'environment variable {name} is not set (needed for {template})')
        return env[name]

    return Path(_VAR.sub(value, _check_template(template)))


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class TrainingList(_Strict):
    items: str
    votes: str
    pairs_manifest: str
    test_lists: list[str]
    rejecting_labels: list[str]
    trend_buckets: int = Field(gt=0)
    external_root: str
    external_caps: dict[str, int | None]
    external_buckets: int = Field(gt=0)

    @field_validator('items', 'votes', 'pairs_manifest', 'external_root')
    @classmethod
    def _path(cls, value):
        return _check_template(value)

    @field_validator('test_lists')
    @classmethod
    def _paths(cls, value):
        return [_check_template(v) for v in value]

    @field_validator('external_caps')
    @classmethod
    def _caps(cls, value):
        if any(cap is not None and cap < 1 for cap in value.values()):
            raise ValueError('external caps must be positive or null')
        return value


class Latents(_Strict):
    families: str
    kinds: list[str] | None = None
    ext: list[str] = []
    tokens_dir: str
    bank_dir: str
    bank_listing: str
    sae: str
    families_json: str

    @field_validator('families', 'tokens_dir', 'bank_dir', 'bank_listing', 'sae', 'families_json')
    @classmethod
    def _path(cls, value):
        return _check_template(value)

    @field_validator('ext')
    @classmethod
    def _paths(cls, value):
        return [_check_template(v) for v in value]


class Inputs(_Strict):
    dinov3_dir: str
    dinov3_rows: list[int]
    vjepa_dir: str
    blur_frozen: str
    blur_meas_root: str
    blur_meas_prefix: str
    rhythm_frozen: str
    blur_out: str
    pose_dir: str
    dwpose_models: str
    props_seed: list[str] = []
    latents: Latents

    @field_validator('dinov3_dir', 'vjepa_dir', 'blur_frozen', 'blur_meas_root',
                     'rhythm_frozen', 'blur_out', 'pose_dir', 'dwpose_models')
    @classmethod
    def _path(cls, value):
        return _check_template(value)

    @field_validator('props_seed')
    @classmethod
    def _paths(cls, value):
        return [_check_template(v) for v in value]


class Gate(_Strict):
    mgen_shift_min: float
    mgen_up_min: float
    mgen_q_max: float
    mvae_q_min: float
    fire_copy_min: float


class Model(_Strict):
    blocks: list[str]
    impute: str
    resolutions: list[str]
    probe_c: float = Field(gt=0)
    fusion_c: float = Field(gt=0)
    max_iter: int = Field(gt=0)
    outer_folds: int = Field(ge=2)
    inner_folds: int = Field(ge=2)
    seed: int
    bootstrap_rounds: int = Field(gt=0)
    bootstrap_seed: int
    bootstrap_percentile: float = Field(gt=0, lt=1)

    @field_validator('blocks')
    @classmethod
    def _blocks(cls, value):
        allowed = {'blur', 'rhythm'}
        if any(b not in allowed and not b.startswith('lat_') for b in value):
            raise ValueError('blocks are blur, rhythm or lat_<generator>')
        if len(set(value)) != len(value):
            raise ValueError('blocks must not repeat')
        return value

    @field_validator('impute')
    @classmethod
    def _impute(cls, value):
        if value not in ('live', 'pooled'):
            raise ValueError('impute must be live or pooled')
        return value


class Sae(_Strict):
    n_latents: int = Field(gt=0)
    k: int = Field(gt=0)
    steps: int = Field(gt=0)
    batch: int = Field(gt=0)
    lr: float = Field(gt=0)
    seed: int


class Families(_Strict):
    min_fire: float = Field(ge=0)
    knn: int = Field(gt=0)
    per_cluster: int = Field(gt=0)
    min_clusters: int = Field(gt=0)
    min_size: int = Field(gt=0)
    max_size: int = Field(gt=0)
    motion_bins: int = Field(gt=1)


class TokenBank(_Strict):
    repo: str
    weights: str
    block: int
    blocks: list[int]
    step: int
    n_steps: int
    tokens: int = Field(gt=0)
    seed: int


class V73Config(_Strict):
    version: str
    work_dir: str
    training_list: TrainingList
    inputs: Inputs
    gate: Gate
    model: Model
    sae: Sae
    families: Families
    token_bank: TokenBank

    @field_validator('work_dir')
    @classmethod
    def _path(cls, value):
        return _check_template(value)


def load_config(path):
    """Read and validate a v7.3 YAML configuration."""
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f'{path}: configuration must be a mapping')
    return V73Config.model_validate(raw)
