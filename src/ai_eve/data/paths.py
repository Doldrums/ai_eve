"""Locations from configs/paths.yaml with ${AI_EVE_*} references taken from the environment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict, field_validator

REFERENCE = re.compile(r'\$\{([A-Za-z0-9_]+)\}')
ENV_PREFIX = 'AI_EVE_'


class Paths(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    work_dir: str
    dwpose_dir: str
    wan_vae_dir: str
    dinov2_model: str
    ffmpeg: str

    @field_validator('*')
    @classmethod
    def _only_project_variables(cls, value: str) -> str:
        for name in REFERENCE.findall(value):
            if not name.startswith(ENV_PREFIX):
                raise ValueError(f'only ${{{ENV_PREFIX}*}} variables may appear in paths, got ${{{name}}}')
        return value


def expand(value: str, env: Mapping[str, str]) -> str:
    """Substitute ${NAME} references and a leading ~; an unset variable is an error."""
    def substitute(match):
        name = match.group(1)
        if not env.get(name):
            raise ValueError(f'environment variable {name} is not set')
        return env[name]

    text = REFERENCE.sub(substitute, value)
    if text.startswith('~') and env.get('HOME'):
        text = env['HOME'] + text[1:]
    return text


def resolve(value: str, env: Mapping[str, str] | None = None) -> Path:
    return Path(expand(value, os.environ if env is None else env))


def default_config_file() -> Path:
    return Path(__file__).resolve().parents[3] / 'configs' / 'paths.yaml'


def load_paths(config_file: str | os.PathLike | None = None) -> Paths:
    import yaml

    with open(config_file or default_config_file(), encoding='utf-8') as handle:
        return Paths.model_validate(yaml.safe_load(handle))
