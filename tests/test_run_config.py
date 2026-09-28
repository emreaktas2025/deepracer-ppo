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


import torch

from src.ppo_core import compute_gae

# Finding I3's fixture: flat critic V=5, rewards 1, 1, -1 (terminal at t=2),
# then a new episode 1, 1, 1; bootstrap value 5, rollout ends mid-episode.
_REWARDS = torch.tensor([1., 1., -1., 1., 1., 1.])
_VALUES = torch.full((6,), 5.0)


def _terminal_adv_and_return(fix_dones):
    from src.run_config import done_after_reset
    # done_buf[t] is next_done at the top of step t; step 3 is the first
    # observation of the new episode.
    dones = torch.tensor([0., 0., 0., done_after_reset(fix_dones), 0., 0.])
    adv, ret = compute_gae(_REWARDS, _VALUES, dones, last_value=torch.tensor(5.0),
                           last_done=torch.tensor(0.0), gamma=0.99, gae_lambda=0.95)
    return adv[2].item(), ret[2].item()


def test_fixed_dones_give_the_correct_terminal_advantage():
    adv, ret = _terminal_adv_and_return(fix_dones=True)
    assert adv == pytest.approx(-6.0, abs=1e-4)
    assert ret == pytest.approx(-1.0, abs=1e-4)


def test_archived_dones_reproduce_finding_i3():
    # cells C/A/B/D/E/P must keep this exact behaviour
    adv, ret = _terminal_adv_and_return(fix_dones=False)
    assert adv == pytest.approx(1.4741, abs=1e-4)
    assert ret == pytest.approx(6.4741, abs=1e-4)


def _cfg(**over):
    base = dict(obs_dim=10, total_timesteps=700000, seed=0, reward='v1',
                stack_mode='ordered', num_frames=1, fix_dones=False)
    base.update(over)
    return base


def test_resume_accepts_an_identical_config():
    from src.run_config import check_resume_compat
    check_resume_compat(_cfg(), _cfg())


@pytest.mark.parametrize('key,value', [
    ('reward', 'v2'), ('stack_mode', 'repeated'), ('num_frames', 4),
    ('fix_dones', True), ('seed', 1), ('total_timesteps', 307200), ('obs_dim', 11),
])
def test_resume_refuses_any_cell_defining_change(key, value):
    from src.run_config import check_resume_compat
    with pytest.raises(RuntimeError, match=key):
        check_resume_compat(_cfg(), _cfg(**{key: value}))


def test_resume_refuses_a_pre_revision8_checkpoint():
    from src.run_config import check_resume_compat
    legacy = {'obs_dim': 10, 'total_timesteps': 700000, 'seed': 0}
    with pytest.raises(RuntimeError, match='predates Revision 8'):
        check_resume_compat(legacy, _cfg())


def _v2_params(progress=10.0):
    # Every field configs/reward_function.py reads (x/y feed the racing line;
    # this pose is waypoint 26 of reInvent2019_wide, before an inside_left corner).
    return dict(progress=progress, steps=20, is_offtrack=False, all_wheels_on_track=True,
                track_width=1.07, distance_from_center=0.2, speed=0.8, steering_angle=10.0,
                x=6.49, y=1.10, is_left_of_center=True)


def test_v2_without_world_name_scores_the_racing_line_as_the_centerline(monkeypatch):
    # C1: the archived v2 client never set WORLD_NAME, so the 30% racing-line
    # term fell back to center_r. pace/run_cell.sh unsets it to reproduce that.
    import configs.reward_function as v2
    from src.run_config import select_reward
    monkeypatch.delenv('WORLD_NAME', raising=False)
    actual = select_reward('v2')(_v2_params())
    monkeypatch.setattr(v2, '_racing_line_match', lambda params, center_r: center_r)
    assert actual == pytest.approx(select_reward('v2')(_v2_params()))
    # and the term is live: with a racing line the same params score differently
    monkeypatch.undo()
    monkeypatch.setenv('WORLD_NAME', 'reInvent2019_wide')
    assert select_reward('v2')(_v2_params()) != pytest.approx(actual)


def test_session_seeds_of_neighbouring_seeds_do_not_collide_under_run_dir():
    # I4: seed s at update u and seed s+1 at update u-1 used to share a stream
    from src.run_config import session_seed
    assert session_seed(0, 3, True) != session_seed(1, 2, True)
    assert session_seed(0, 3, True) == session_seed(0, 3, True)
    assert 0 <= session_seed(4, 17, True) < 2 ** 32
    streams = {session_seed(s, u, True) for s in range(5) for u in range(50)}
    assert len(streams) == 250


def test_session_seed_without_run_dir_is_the_legacy_offset():
    from src.run_config import session_seed
    assert all(session_seed(s, u, False) == s + u for s in range(5) for u in range(10))
