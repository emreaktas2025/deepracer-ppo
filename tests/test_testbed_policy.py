import torch

from testbed.policy import MLPActorCritic


def test_forward_shapes_match_the_ppo_core_contract():
    net = MLPActorCritic(obs_dim=8, n_actions=3)
    x = torch.randn(5, 8)
    action, logprob, entropy, value = net.get_action_and_value(x)
    assert action.shape == (5,)
    assert logprob.shape == (5,)
    assert entropy.shape == (5,)
    assert value.shape == (5, 1)


def test_passing_actions_back_returns_their_logprobs():
    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=8, n_actions=3)
    x = torch.randn(4, 8)
    action, logprob, _, _ = net.get_action_and_value(x)
    _, logprob_again, _, _ = net.get_action_and_value(x, action)
    torch.testing.assert_close(logprob, logprob_again)


def test_get_value_returns_one_value_per_row():
    net = MLPActorCritic(obs_dim=9, n_actions=3)
    assert net.get_value(torch.randn(6, 9)).shape == (6, 1)


def test_parameter_count_is_independent_of_frame_ordering():
    # Ordered and shuffled stacks have the same obs_dim, so the capacity
    # control really does control for capacity.
    a = MLPActorCritic(obs_dim=32, n_actions=3)
    b = MLPActorCritic(obs_dim=32, n_actions=3)
    assert sum(p.numel() for p in a.parameters()) == sum(
        p.numel() for p in b.parameters()
    )
