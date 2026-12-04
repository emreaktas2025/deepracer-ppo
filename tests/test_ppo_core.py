import copy

import numpy as np
import torch
import torch.nn as nn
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
        'values': torch.randn(n),
    }
    cfg = PPOConfig(
        clip_coef=0.2, ent_coef=0.015, vf_coef=0.5, max_grad_norm=0.5,
        num_epochs=2, minibatch_size=4,
    )
    stats = ppo_update(agent, optimizer, batch, cfg)
    for key in ('policy_loss', 'value_loss', 'entropy', 'total_loss', 'approx_kl', 'clip_frac'):
        assert key in stats
        assert torch.isfinite(torch.tensor(stats[key]))
    assert not torch.allclose(before, agent.actor.weight)


def test_ppo_update_uses_clipped_value_loss_not_plain_mse():
    # Freeze the critic to a constant output (weight zero, fixed bias) so the
    # pre-update forward value is exactly known regardless of obs, then pick
    # a rollout-time value far enough away that clipping actually changes the
    # loss. A plain-MSE value loss (ignoring `values`) would give 0.5*16=8.0;
    # the correct PPO2-style clipped loss gives 11.52 (worked below).
    torch.manual_seed(0)
    agent = _TinyAgent()
    with torch.no_grad():
        agent.critic.weight.zero_()
        agent.critic.bias.fill_(1.0)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-2)

    batch = {
        'obs': torch.zeros(1, 3),
        'actions': torch.tensor([0]),
        'logprobs': torch.tensor([0.0]),
        'advantages': torch.tensor([0.0]),
        'returns': torch.tensor([5.0]),
        'values': torch.tensor([0.0]),  # rollout-time value; current critic outputs 1.0
    }
    cfg = PPOConfig(
        clip_coef=0.2, ent_coef=0.0, vf_coef=1.0, max_grad_norm=10.0,
        num_epochs=1, minibatch_size=1,
    )
    stats = ppo_update(agent, optimizer, batch, cfg)

    # new_value=1.0, old_value=0.0, diff=1.0 clipped to +-0.2 -> v_clipped=0.2
    # v_loss_unclipped = (1.0 - 5.0)**2 = 16.0
    # v_loss_clipped   = (0.2 - 5.0)**2 = 23.04
    # value_loss = 0.5 * max(16.0, 23.04) = 11.52
    assert stats['value_loss'] == pytest.approx(11.52, abs=1e-4)


def _frozen_ppo_update(agent, optimizer, batch, cfg: PPOConfig) -> dict[str, float]:
    """
    The pre-extraction PPO update rule, verbatim (only renamed to local
    variables) from commit a93c91d, deepracer/src/run.py lines ~326-384 --
    recoverable with `git show a93c91d:deepracer/src/run.py`. This is a
    DIFFERENTIAL FIXTURE for test_ppo_update_matches_the_pre_extraction_rule
    below, not code under test itself: do not "clean it up" to match
    ppo_core's style, and do not delete it. See that test's docstring for why.
    """
    b_obs = batch['obs'].reshape(-1, batch['obs'].shape[-1])
    b_actions = batch['actions'].reshape(-1)
    b_logprobs = batch['logprobs'].reshape(-1)
    b_advantages = batch['advantages'].reshape(-1)
    b_returns = batch['returns'].reshape(-1)
    b_values = batch['values'].reshape(-1)
    num_steps = b_obs.shape[0]
    device = b_obs.device

    b_advantages = (
        (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
    )

    clip_fracs = []
    for _epoch in range(cfg.num_epochs):
        indices = torch.randperm(num_steps, device=device)
        for start in range(0, num_steps, cfg.minibatch_size):
            mb_idx = indices[start:start + cfg.minibatch_size]

            _, new_logp, entropy, new_value = agent.get_action_and_value(
                b_obs[mb_idx], b_actions[mb_idx]
            )
            log_ratio = new_logp - b_logprobs[mb_idx]
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clip_fracs.append(
                    ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
                )

            mb_adv = b_advantages[mb_idx]

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            new_value = new_value.squeeze()
            v_loss_unclipped = (new_value - b_returns[mb_idx]) ** 2
            v_clipped = b_values[mb_idx] + torch.clamp(
                new_value - b_values[mb_idx], -cfg.clip_coef, cfg.clip_coef
            )
            v_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

    return {
        'policy_loss': pg_loss.item(),
        'value_loss': v_loss.item(),
        'entropy': entropy_loss.item(),
        'total_loss': loss.item(),
        'approx_kl': approx_kl.item(),
        'clip_frac': float(np.mean(clip_fracs)),
    }


def test_ppo_update_matches_the_pre_extraction_rule_bit_for_bit():
    """
    DIFFERENTIAL PARITY TEST. DO NOT DELETE.

    ppo_core.ppo_update was extracted out of src/run.py's inline update block
    during this branch. That extraction diverged from the original update
    rule in six ways; only the clipped-value-loss divergence is pinned by
    test_ppo_update_uses_clipped_value_loss_not_plain_mse above. Whole-batch
    (not per-minibatch) advantage normalization, stats taken from the last
    minibatch of the last epoch rather than averaged, clip_frac averaged
    across every minibatch of every epoch, and -- most importantly -- the
    exact torch.randperm shuffle order (which determines whether thresholds
    calibrated on archived DeepRacer/testbed runs still apply) have no
    pinning test of their own and could regress silently.

    This test runs `_frozen_ppo_update` (the original rule, frozen verbatim
    above) and `ppo_core.ppo_update` from bit-identical initial parameters,
    an identical batch, and an identical torch RNG stream (reseeded
    immediately before each call), and asserts the two produce bit-identical
    post-update parameters and identical stats. It is the only test that
    keeps ppo_core honest against those archived-run-calibrated thresholds --
    if it is deleted, ppo_core can drift and nothing else will catch it.
    """
    torch.manual_seed(0)
    agent_frozen = _TinyAgent()
    agent_new = copy.deepcopy(agent_frozen)  # bit-identical initial parameters
    optimizer_frozen = torch.optim.Adam(agent_frozen.parameters(), lr=1e-2)
    optimizer_new = torch.optim.Adam(agent_new.parameters(), lr=1e-2)

    torch.manual_seed(1)  # fixture batch, independent of either update's RNG use
    batch_size = 512
    batch = {
        'obs': torch.randn(batch_size, 3),
        'actions': torch.randint(0, 2, (batch_size,)),
        'logprobs': torch.randn(batch_size),
        'advantages': torch.randn(batch_size),
        'returns': torch.randn(batch_size),
        'values': torch.randn(batch_size),
    }
    cfg = PPOConfig(
        clip_coef=0.2, ent_coef=0.015, vf_coef=0.5, max_grad_norm=0.5,
        num_epochs=4, minibatch_size=128,
    )

    torch.manual_seed(42)  # both runs must consume the identical RNG stream
    frozen_stats = _frozen_ppo_update(agent_frozen, optimizer_frozen, batch, cfg)
    torch.manual_seed(42)
    new_stats = ppo_update(agent_new, optimizer_new, batch, cfg)

    for key in ('policy_loss', 'value_loss', 'entropy', 'total_loss', 'approx_kl', 'clip_frac'):
        assert new_stats[key] == frozen_stats[key], key

    frozen_state = agent_frozen.state_dict()
    new_state = agent_new.state_dict()
    assert frozen_state.keys() == new_state.keys()
    for name in frozen_state:
        assert torch.equal(frozen_state[name], new_state[name]), name


def test_value_loss_clipping_can_be_turned_off():
    torch.manual_seed(0)

    class A(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(3, 3)
            self.v = nn.Linear(3, 1)

        def get_action_and_value(self, x, action):
            dist = torch.distributions.Categorical(logits=self.l(x))
            return action, dist.log_prob(action), dist.entropy(), self.v(x)

    a = A()
    x = torch.randn(8, 3)
    with torch.no_grad():
        acts = torch.randint(0, 3, (8,))
        _, lp, _, v = a.get_action_and_value(x, acts)
    v = v.reshape(-1)
    # old values sit 1.0 below the current critic, returns 100 above it:
    #   unclipped: 0.5 * 100^2                        = 5000
    #   clipped:   v_clip = old + clamp(1.0, +-0.2) -> residual 100.8 -> 0.5 * 100.8^2 = 5080.32
    batch = {'obs': x, 'actions': acts, 'logprobs': lp, 'advantages': torch.randn(8),
             'returns': v + 100.0, 'values': v - 1.0}
    base = dict(clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1e9, num_epochs=1, minibatch_size=8)

    def run(**kw):
        agent = copy.deepcopy(a)
        return ppo_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), batch, PPOConfig(**base, **kw))

    assert run()['value_loss'] == pytest.approx(5080.32, rel=1e-4)                 # default: clipped
    assert run(clip_value_loss=False)['value_loss'] == pytest.approx(5000.0, rel=1e-4)
    assert PPOConfig(**base).clip_value_loss is True


def test_normalize_advantage_per_minibatch_matches_default_when_batch_is_one_minibatch():
    # With exactly one minibatch, per-minibatch normalization sees the same
    # set of advantages as whole-batch normalization does (just possibly in a
    # different order), and every quantity ppo_update computes -- means,
    # policy_loss, value_loss -- is a mean over the batch, which is invariant
    # to the order of its terms. So the two normalization modes must agree.
    torch.manual_seed(0)
    agent = _TinyAgent()
    n = 8
    batch = {
        'obs': torch.randn(n, 3),
        'actions': torch.randint(0, 2, (n,)),
        'logprobs': torch.randn(n),
        'advantages': torch.randn(n),
        'returns': torch.randn(n),
        'values': torch.randn(n),
    }
    base = dict(clip_coef=0.2, ent_coef=0.015, vf_coef=0.5, max_grad_norm=0.5,
                num_epochs=1, minibatch_size=n)

    agent_default = copy.deepcopy(agent)
    stats_default = ppo_update(
        agent_default, torch.optim.Adam(agent_default.parameters(), lr=1e-2), batch, PPOConfig(**base)
    )

    agent_flag = copy.deepcopy(agent)
    stats_flag = ppo_update(
        agent_flag, torch.optim.Adam(agent_flag.parameters(), lr=1e-2), batch,
        PPOConfig(**base, normalize_advantage_per_minibatch=True),
    )

    for key in ('policy_loss', 'value_loss', 'entropy', 'total_loss', 'approx_kl', 'clip_frac'):
        assert stats_default[key] == pytest.approx(stats_flag[key], abs=1e-6), key


def test_normalize_advantage_per_minibatch_uses_per_minibatch_statistics(monkeypatch):
    # Freeze the actor at zero weight/bias with an all-zero obs, so its
    # logits are always [0, 0] regardless of input: log_prob(any action) is
    # always ln(0.5). Pick rollout-time logprobs equal to that, so ratio == 1
    # exactly. Use SGD with lr=0 so the (still-frozen) actor never changes
    # across minibatches/epochs, keeping ratio == 1 for the whole call. Then
    # with clip_coef=0.2, clamp(1, 0.8, 1.2) == 1 too, so
    # policy_loss == mean(-mb_adv) for whichever advantages land in ppo_update's
    # last minibatch -- letting us hand-compute the expected value exactly.
    torch.manual_seed(0)
    agent = _TinyAgent()
    with torch.no_grad():
        agent.actor.weight.zero_()
        agent.actor.bias.zero_()
    n = 4
    batch = {
        'obs': torch.zeros(n, 3),
        'actions': torch.zeros(n, dtype=torch.long),
        'logprobs': torch.full((n,), float(np.log(0.5))),
        'advantages': torch.tensor([1.0, 3.0, 100.0, 300.0]),
        'returns': torch.zeros(n),
        'values': torch.zeros(n),
    }
    cfg = PPOConfig(clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1e9,
                     num_epochs=1, minibatch_size=2, normalize_advantage_per_minibatch=True)

    # Pin the shuffle order so the last minibatch is deterministically [2, 3].
    monkeypatch.setattr(torch, 'randperm', lambda n_, **kw: torch.arange(n_))
    optimizer = torch.optim.SGD(agent.parameters(), lr=0.0)
    stats = ppo_update(agent, optimizer, batch, cfg)

    mb_adv = torch.tensor([100.0, 300.0])  # last minibatch's raw advantages
    normalized = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
    expected_policy_loss = (-normalized).mean().item()
    assert stats['policy_loss'] == pytest.approx(expected_policy_loss, abs=1e-6)

    # A whole-batch normalization of the same last minibatch would use the
    # full batch's mean/std instead, giving a different value.
    whole = torch.tensor([1.0, 3.0, 100.0, 300.0])
    whole_normalized = (whole - whole.mean()) / (whole.std() + 1e-8)
    default_expected = (-whole_normalized[2:]).mean().item()
    assert stats['policy_loss'] != pytest.approx(default_expected, abs=1e-6)
