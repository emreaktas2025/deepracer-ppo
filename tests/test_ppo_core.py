import torch
import pytest

from src.ppo_core import compute_gae, ppo_update, PPOConfig


def test_gae_on_a_two_step_episode_matches_hand_computation():
    # r = [1, 2], v = [0.5, 0.5], no dones, bootstrap value 0, gamma .9, lam .8
    # delta_1 = 2 + .9*0 - .5      = 1.5      -> adv_1 = 1.5
    # delta_0 = 1 + .9*.5 - .5     = 0.95     -> adv_0 = .95 + .9*.8*1.5 = 2.03
    adv, ret = compute_gae(
        rewards=torch.tensor([1.0, 2.0]),
        values=torch.tensor([0.5, 0.5]),
        dones=torch.tensor([0.0, 0.0]),
        last_value=torch.tensor(0.0),
        last_done=torch.tensor(0.0),
        gamma=0.9,
        gae_lambda=0.8,
    )
    assert adv[1].item() == pytest.approx(1.5, abs=1e-6)
    assert adv[0].item() == pytest.approx(2.03, abs=1e-6)
    # returns = advantages + values
    assert ret[0].item() == pytest.approx(2.53, abs=1e-6)


def test_gae_stops_bootstrapping_across_a_terminal_step():
    # done at index 1 means step 0 must not bootstrap through it.
    adv, _ = compute_gae(
        rewards=torch.tensor([1.0, 2.0]),
        values=torch.tensor([0.5, 0.5]),
        dones=torch.tensor([0.0, 1.0]),
        last_value=torch.tensor(0.0),
        last_done=torch.tensor(0.0),
        gamma=0.9,
        gae_lambda=0.8,
    )
    # delta_0 = 1 + .9*.5*(1-done_1) - .5 = 1 - .5 = 0.5, and no lambda carry
    assert adv[0].item() == pytest.approx(0.5, abs=1e-6)


class _TinyAgent(torch.nn.Module):
    """Minimal actor-critic with the interface ppo_update requires."""
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(3, 2)
        self.critic = torch.nn.Linear(3, 1)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x)


def test_ppo_update_returns_finite_losses_and_changes_parameters():
    torch.manual_seed(0)
    agent = _TinyAgent()
    before = agent.actor.weight.detach().clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-2)
    n = 8
    batch = {
        'obs': torch.randn(n, 3),
        'actions': torch.randint(0, 2, (n,)),
        'logprobs': torch.randn(n),
        'advantages': torch.randn(n),
        'returns': torch.randn(n),
    }
    cfg = PPOConfig(
        clip_coef=0.2, ent_coef=0.015, vf_coef=0.5, max_grad_norm=0.5,
        num_epochs=2, minibatch_size=4,
    )
    stats = ppo_update(agent, optimizer, batch, cfg)
    for key in ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clipfrac'):
        assert key in stats
        assert torch.isfinite(torch.tensor(stats[key]))
    assert not torch.allclose(before, agent.actor.weight)
