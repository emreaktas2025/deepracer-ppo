from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_v1_reward_module_is_byte_identical_to_the_recovered_v1():
    # cell C must train on exactly the reward the archived plateau run used
    assert (ROOT / 'deepracer/configs/reward_function_v1.py').read_bytes() == \
        (ROOT / 'analysis/reward_v1.py').read_bytes()


def test_select_reward_returns_the_v1_and_v2_functions():
    from src.run_config import select_reward
    import configs.reward_function as v2
    import configs.reward_function_v1 as v1
    assert select_reward('v1') is v1.reward_function
    assert select_reward('v2') is v2.reward_function


def test_select_reward_rejects_unknown_names():
    from src.run_config import select_reward
    with pytest.raises(ValueError, match='v3'):
        select_reward('v3')
