import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prep', ROOT / 'pace' / 'prepare_configs.py')
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)


def test_committed_config_is_not_a_time_trial():
    # why this module exists: the repo's file resolves to head-to-bot
    from src.utils import get_race_type
    assert get_race_type(str(ROOT / 'deepracer/configs/environment_params.yaml')) == 'head_to_bot'


def test_prepared_config_is_a_time_trial_on_the_requested_world(tmp_path):
    from src.utils import get_race_type
    dest = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    params = dest / 'environment_params.yaml'
    assert get_race_type(str(params)) == 'time_trial'
    assert yaml.safe_load(params.read_text())['WORLD_NAME'] == 'reInvent2019_wide'


def test_prepared_config_keeps_the_rest_of_configs(tmp_path):
    dest = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    assert (dest / 'agent_params.json').read_bytes() == \
        (ROOT / 'deepracer/configs/agent_params.json').read_bytes()
    assert not (dest / '__pycache__').exists()


def test_prepare_is_idempotent_on_resume(tmp_path):
    a = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    b = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    assert a == b
