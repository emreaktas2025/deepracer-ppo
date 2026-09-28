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


def test_guard_against_dest_equal_to_source():
    # Must not allow dest == src to prevent rmtree of source
    src = ROOT / 'deepracer/configs'
    try:
        prep.prepare_configs(src, src, 'reInvent2019_wide')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "must not equal src" in str(e)
    # Verify source still exists after the guard prevented deletion
    assert src.exists()


def test_guard_against_dest_equal_to_repo_root():
    # Must not allow dest == REPO to prevent rmtree of repository
    try:
        prep.prepare_configs(ROOT / 'deepracer/configs', ROOT, 'reInvent2019_wide')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "inside the repository" in str(e) or "ancestor" in str(e)
    # Verify repo still exists after the guard prevented deletion
    assert ROOT.exists()


def test_guard_against_dest_inside_repo():
    # Must not allow dest inside the repository to prevent accidental repo deletion
    dest_inside_repo = ROOT / 'deepracer' / 'some_new_dir'
    try:
        prep.prepare_configs(ROOT / 'deepracer/configs', dest_inside_repo, 'reInvent2019_wide')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "inside the repository" in str(e)
    # Verify the repo still exists (we never tried to delete anything)
    assert ROOT.exists()
