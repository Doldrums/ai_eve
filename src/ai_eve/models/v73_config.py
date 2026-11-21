"""Validated configuration of the version 7.3 detector."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

_VARIABLE = re.compile(r'\$\{([^}]*)\}')


def _template(value):
    for name in _VARIABLE.findall(value):
        if not re.fullmatch(r'AI_EVE_[A-Z0-9_]+', name):
            raise ValueError(f'paths may only use ${{AI_EVE_*}} variables, got ${{{name}}}')
    if '$' in _VARIABLE.sub('', value):
        raise ValueError(f'malformed variable in {value!r}')
    return value


Template = Annotated[str, AfterValidator(_template)]
Positive = Annotated[int, Field(gt=0)]


def expand(template, environ=None):
    """Path of a template with its AI_EVE_* variables substituted."""
    env = os.environ if environ is None else environ

    def substitute(match):
        name = match.group(1)
        if not env.get(name):
            raise KeyError(f'{name} is not set (needed for {template})')
        return env[name]

    return Path(_VARIABLE.sub(substitute, _template(template)))


class Section(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class TrainingList(Section):
    clips: Template
    votes: Template
    pairs: Template
    held_out: Template
    external: Template
    rejecting_labels: list[str]
    trend_buckets: Positive
    external_caps: dict[str, Positive]
    external_buckets: Positive


class Inputs(Section):
    dinov3: Template
    vjepa: Template
    pose: Template
    blur: Template
    dwpose: Template


class Latents(Section):
    sae: Template
    bank_tokens: Template
    families: Template
    bank: Template
    tokens: Template
    token_features: Template


class Gate(Section):
    shift_min: float
    up_min: float
    copy_q_max: float
    vae_q_min: float
    copy_fire_min: float


class Model(Section):
    resolutions: list[str]
    probe_c: float = Field(gt=0)
    fusion_c: float = Field(gt=0)
    max_iter: Positive
    outer_folds: int = Field(ge=2)
    inner_folds: int = Field(ge=2)
    seed: int
    bootstrap_rounds: Positive
    bootstrap_seed: int
    bootstrap_percentile: float = Field(gt=0, lt=1)


class Sae(Section):
    n_latents: Positive
    k: Positive
    steps: Positive
    batch: Positive
    lr: float = Field(gt=0)
    seed: int


class Families(Section):
    min_fire: float = Field(ge=0)
    knn: Positive
    per_cluster: Positive
    min_clusters: Positive
    min_size: Positive
    max_size: Positive
    motion_bins: int = Field(gt=1)


class TokenBank(Section):
    repo: Template
    weights: Template
    block: int
    step: int
    n_steps: Positive
    tokens: Positive
    seed: int


class Config(Section):
    version: str
    work_dir: Template
    training_list: TrainingList
    inputs: Inputs
    latents: Latents
    gate: Gate
    model: Model
    sae: Sae
    families: Families
    token_bank: TokenBank


def load_config(path):
    with open(path, encoding='utf-8') as handle:
        return Config.model_validate(yaml.safe_load(handle))
