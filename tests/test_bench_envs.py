import numpy as np
import pytest

from benchmarks.envs import ARMS, ENV_SPECS, gate_threshold, make_env


def test_zoo_values_are_pinned_verbatim():
    cp = ENV_SPECS['CartPole-v1']['zoo']
    assert (cp['n_envs'], cp['n_timesteps'], cp['n_steps'], cp['batch_size'], cp['gae_lambda'],
            cp['gamma'], cp['n_epochs'], cp['ent_coef'], cp['learning_rate'], cp['lr_linear'],
            cp['clip_range'], cp['clip_linear'], cp['normalize']) == \
        (8, 100_000, 32, 256, 0.8, 0.98, 20, 0.0, 0.001, True, 0.2, True, False)
    ac = ENV_SPECS['Acrobot-v1']['zoo']
    assert (ac['normalize'], ac['n_envs'], ac['n_timesteps'], ac['n_steps'], ac['batch_size'],
            ac['gae_lambda'], ac['gamma'], ac['n_epochs'], ac['ent_coef'], ac['learning_rate'],
            ac['lr_linear']) == (True, 16, 1_000_000, 256, 64, 0.94, 0.99, 4, 0.0, 3e-4, False)
    ll = ENV_SPECS['LunarLander-v3']['zoo']
    assert (ll['n_envs'], ll['n_timesteps'], ll['n_steps'], ll['batch_size'], ll['gae_lambda'],
            ll['gamma'], ll['n_epochs'], ll['ent_coef']) == (16, 1_000_000, 1024, 64, 0.98, 0.999, 4, 0.01)
    for spec in ENV_SPECS.values():
        z = spec['zoo']
        assert (z['vf_coef'], z['max_grad_norm'], z['hidden']) == (0.5, 0.5, 64)


def test_gate_thresholds():
    assert gate_threshold('CartPole-v1') == pytest.approx(450.0)
    assert gate_threshold('Acrobot-v1') == pytest.approx(-80.8566)
    assert gate_threshold('LunarLander-v3') == pytest.approx(217.9071)


def test_arms():
    assert set(ARMS) == {'full', 'masked_k1', 'masked_k2', 'masked_k4', 'masked_k4_repeated',
                         'masked_k4_shuffled', 'masked_gru'}
    assert ARMS['full'] == dict(mask=False, num_frames=1, stack_mode='ordered', policy='mlp')
    assert ARMS['masked_gru'] == dict(mask=True, num_frames=1, stack_mode='ordered', policy='gru')


@pytest.mark.parametrize('name', ['CartPole-v1', 'Acrobot-v1'])
def test_masked_frame_keeps_exactly_the_declared_components(name):
    import gymnasium as gym
    raw = gym.make(name); full_obs, _ = raw.reset(seed=3)
    env = make_env(name, 'masked_k1', seed=3)
    obs, _ = env.reset(seed=3)
    np.testing.assert_array_equal(obs, full_obs[ENV_SPECS[name]['keep']].astype(np.float32))


def test_cartpole_mask_drops_velocities():
    assert ENV_SPECS['CartPole-v1']['keep'] == [0, 2]
    assert ENV_SPECS['Acrobot-v1']['keep'] == [0, 1, 2, 3]
    assert ENV_SPECS['LunarLander-v3']['keep'] == [0, 1, 4, 6, 7]


def test_stacked_and_repeated_arms_have_the_same_dimension():
    a = make_env('CartPole-v1', 'masked_k4', seed=0)
    b = make_env('CartPole-v1', 'masked_k4_repeated', seed=0)
    assert a.observation_space.shape == b.observation_space.shape == (8,)
    b.reset(seed=0)
    obs, *_ = b.step(0)
    np.testing.assert_array_equal(obs, np.tile(obs[-2:], 4))


def test_lunarlander_mask_keeps_position_angle_and_legs():
    import gymnasium as gym
    raw = gym.make('LunarLander-v3'); full_obs, _ = raw.reset(seed=5)
    obs, _ = make_env('LunarLander-v3', 'masked_k1', seed=5).reset(seed=5)
    np.testing.assert_array_equal(obs, full_obs[[0, 1, 4, 6, 7]].astype(np.float32))
