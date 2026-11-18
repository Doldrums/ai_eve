"""Locations of caches, models, weights and benchmark lists.

They come from ``configs/paths.yaml`` (or the file named by ``AI_EVE_PATHS``), and every
entry can be overridden by ``AI_EVE_<KEY>``; nested keys join with ``__``, for example
``AI_EVE_WORK_DIR``. Validation is separate from reading the file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict

ENV_PREFIX = 'AI_EVE_'
CONFIG_ENV = 'AI_EVE_PATHS'


class Bench11Paths(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    clip_list: Path
    keep: Path
    roles: Path
    pages: Path
    reference: Path


class LegacyPaths(BaseModel):
    """Feature stores of the research runs, read only with ``--reuse-cached``."""
    model_config = ConfigDict(extra='forbid', frozen=True)
    blur: Path
    rhythm: Path
    dino: Path
    resnet: Path


class Paths(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    work_dir: Path
    dwpose_dir: Path
    weights_v7: Path | None = None
    dinov2_model: str | None = None
    wan_vae_dir: Path | None = None
    ffmpeg: Path | None = None
    bench11: Bench11Paths | None = None
    legacy: LegacyPaths | None = None


def expand(value: str, env: Mapping[str, str]) -> str:
    """``~`` and ``${VAR}`` / ``$VAR`` expansion against ``env`` (pure)."""
    text = str(value)
    for name in sorted(env, key=len, reverse=True):
        text = text.replace('${' + name + '}', env[name]).replace('$' + name, env[name])
    if text.startswith('~'):
        text = env.get('HOME', '~') + text[1:]
    return text


def apply_overrides(raw: dict, env: Mapping[str, str], prefix: str = ENV_PREFIX) -> dict:
    """Return a copy of ``raw`` with ``AI_EVE_*`` overrides and expansion applied (pure)."""
    out = {}
    for key, value in raw.items():
        name = prefix + key.upper()
        if isinstance(value, dict):
            out[key] = apply_overrides(value, env, name + '__')
        else:
            out[key] = expand(env.get(name, value), env)
    return out


def resolve(raw: dict, env: Mapping[str, str]) -> Paths:
    """Validated paths from the parsed YAML mapping and an environment (pure)."""
    if not isinstance(raw, dict):
        raise ValueError('paths config must be a mapping')
    return Paths.model_validate(apply_overrides(raw, env))


def default_config_file() -> Path:
    return Path(__file__).resolve().parents[3] / 'configs' / 'paths.yaml'


def load_paths(config_file: str | os.PathLike | None = None,
               env: Mapping[str, str] | None = None) -> Paths:
    """Read the YAML file (side effect) and resolve it against the process environment."""
    import yaml

    env = dict(os.environ if env is None else env)
    path = Path(config_file or env.get(CONFIG_ENV) or default_config_file())
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    return resolve(raw, env)
