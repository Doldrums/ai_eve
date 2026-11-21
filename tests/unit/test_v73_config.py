from pathlib import Path

import pytest
import yaml

from ai_eve.models.v73_config import Config, expand, load_config

CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'v73.yaml'


def raw():
    with open(CONFIG, encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def test_shipped_configuration_validates_and_keeps_templates():
    cfg = load_config(CONFIG)
    assert cfg.inputs.dinov3.startswith('${AI_EVE_WORK}')
    assert cfg.model.outer_folds == 5 and cfg.token_bank.block == 36


def test_expand_uses_only_ai_eve_variables():
    assert expand('${AI_EVE_WORK}/x', {'AI_EVE_WORK': '/w'}) == Path('/w/x')
    with pytest.raises(KeyError):
        expand('${AI_EVE_WORK}/x', {})
    with pytest.raises(ValueError):
        expand('${HOME}/x', {'HOME': '/h'})


@pytest.mark.parametrize('section, key, value', [
    ('inputs', 'pose', '$HOME/pose'),
    ('model', 'outer_folds', 1),
    ('training_list', 'external_caps', {'ttdf': 0}),
    ('model', 'unknown', 1),
])
def test_invalid_settings_are_rejected(section, key, value):
    data = raw()
    data[section][key] = value
    with pytest.raises(ValueError):
        Config.model_validate(data)
