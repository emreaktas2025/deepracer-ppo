import torch

from benchmarks.policy import SeparateMLPActorCritic


def test_actor_and_critic_share_no_parameters():
    p = SeparateMLPActorCritic(4, 2)
    actor = {id(t) for t in p.actor.parameters()}
    critic = {id(t) for t in p.critic.parameters()}
    assert actor and critic and not actor & critic
    assert set(map(id, p.parameters())) == actor | critic


def test_interface_shapes_and_near_uniform_initial_policy():
    torch.manual_seed(0)
    p = SeparateMLPActorCritic(4, 3)
    x = torch.randn(5, 4)
    a, lp, ent, v = p.get_action_and_value(x)
    assert a.shape == lp.shape == ent.shape == (5,) and v.shape == (5, 1)
    assert torch.allclose(ent, torch.full((5,), torch.log(torch.tensor(3.0))), atol=0.02)
    assert p.get_value(x).shape == (5, 1)
