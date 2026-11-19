from pathlib import Path

import pytest
import yaml

from ai_eve.models.v73_config import V73Config, expand, load_config

CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'v73.yaml'


def raw():
    with open(CONFIG, encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def test_shipped_configuration_validates_and_keeps_templates():
    cfg = load_config(CONFIG)
    assert cfg.model.blocks == ['blur', 'lat_mtv'] and cfg.model.impute == 'live'
    assert cfg.inputs.dinov3_dir.startswith('${AI_EVE_RUNS}')
    assert cfg.token_bank.block in cfg.token_bank.blocks


def test_expand_uses_only_ai_eve_variables():
    assert expand('${AI_EVE_RUNS}/x', {'AI_EVE_RUNS': '/r'}) == Path('/r/x')
    with pytest.raises(KeyError):
        expand('${AI_EVE_RUNS}/x', {})
    with pytest.raises(ValueError):
        expand('${HOME}/x', {'HOME': '/h'})


@pytest.mark.parametrize('section, key, value', [
    ('model', 'impute', 'mean'),
    ('model', 'blocks', ['blur', 'blur']),
    ('model', 'blocks', ['joins']),
    ('inputs', 'pose_dir', '$HOME/pose'),
    ('model', 'unknown', 1),
])
def test_invalid_settings_are_rejected(section, key, value):
    data = raw()
    data[section][key] = value
    with pytest.raises(ValueError):
        V73Config.model_validate(data)
