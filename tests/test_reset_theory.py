"""The reset-leak theory, checked exactly on small tabular problems.

Two kinds of check. The algebra (`analysis.reset_theory`) is checked against identities that
follow from it. The link to the trainer is checked by running the study's own `compute_gae` on
sampled experience with a fractional done flag and comparing with the tabular answer.
"""
import numpy as np
import pytest
import torch

from analysis.reset_theory import (
    ResetMDP, action_values, ending_discount, optimal, policy_value, sprint_or_cruise, sprint_threshold,
)
from benchmarks.train import keep_channel
from src.ppo_core import compute_gae

LEAKS = (0.0, 0.5, 1.0)


def random_mdp(seed: int, states: int = 5, actions: int = 3, gamma: float = 0.9,
               deterministic: bool = False, reward=None) -> ResetMDP:
    """A random problem in which every state-action pair can end the episode. With
    `deterministic`, each pair has one outcome and every episode starts in the same state, so
    a sampled step equals its expectation."""
    rng = np.random.default_rng(seed)
    if deterministic:
        term = (rng.random((states, actions)) < 0.3).astype(float)
        term[rng.integers(states), rng.integers(actions)] = 1.0          # at least one way to end
        nxt = np.eye(states)[rng.integers(states, size=(states, actions))]
        mu0 = np.eye(states)[rng.integers(states)]
    else:
        term = rng.uniform(0.05, 0.5, (states, actions))
        nxt = rng.dirichlet(np.ones(states), (states, actions))
        mu0 = rng.dirichlet(np.ones(states))
    P = nxt * (1.0 - term)[..., None]
    R = rng.normal(size=(states, actions)) if reward is None else np.full((states, actions), float(reward))
    return ResetMDP(P=P, R=R, term=term, mu0=mu0, gamma=gamma)


def random_policy(mdp: ResetMDP, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(mdp.R.shape[1]), mdp.R.shape[0])


def rollout(mdp: ResetMDP, policy: np.ndarray, steps: int, seed: int) -> dict:
    """Experience in the trainer's layout: `dones[t]` is 1 when `states[t]` is the first state
    of a new episode, which is the only record that the step before it ended one."""
    rng = np.random.default_rng(seed)
    S, A = mdp.R.shape
    states, actions, rewards, dones = [], [], [], []
    s, done = rng.choice(S, p=mdp.mu0), 0.0
    for _ in range(steps):
        a = rng.choice(A, p=policy[s])
        states.append(s); actions.append(a); rewards.append(mdp.R[s, a]); dones.append(done)
        if rng.random() < mdp.term[s, a]:
            s, done = rng.choice(S, p=mdp.mu0), 1.0
        else:
            s, done = rng.choice(S, p=mdp.P[s, a] / mdp.P[s, a].sum()), 0.0
    return dict(states=np.array(states), actions=np.array(actions), rewards=torch.tensor(rewards),
                dones=torch.tensor(dones), last_state=s, last_done=torch.tensor(done))


def gae_on(batch: dict, values: np.ndarray, leak: float, gamma: float, lam: float):
    """The study's GAE with the leak applied the way the trainer applies it: the flag after an
    episode end is 1 - leak, not 1."""
    v = torch.tensor(values)
    return compute_gae(batch['rewards'], v[batch['states']], batch['dones'] * (1.0 - leak),
                       v[batch['last_state']], batch['last_done'] * (1.0 - leak), gamma, lam)


@pytest.mark.parametrize('leak', LEAKS)
def test_one_step_advantages_are_the_reset_problems_advantages(leak):
    mdp = random_mdp(seed=1, deterministic=True)
    policy = random_policy(mdp, seed=2)
    V = policy_value(mdp, policy, leak)
    Q = action_values(mdp, V, leak)
    batch = rollout(mdp, policy, steps=400, seed=3)
    adv, _ = gae_on(batch, V, leak, mdp.gamma, lam=0.0)
    expected = Q[batch['states'], batch['actions']] - V[batch['states']]
    np.testing.assert_allclose(adv.numpy()[:-1], expected[:-1], atol=1e-10)


@pytest.mark.parametrize('leak', LEAKS)
def test_the_critic_is_trained_toward_the_reset_problems_value(leak):
    """With lambda = 1 the return target does not depend on the critic, so a critic that starts
    at zero is regressed onto whatever the targets average to. That average is the value of the
    problem in which an ending is a transition to a start state, discounted by gamma * leak."""
    mdp = random_mdp(seed=4)
    policy = random_policy(mdp, seed=5)
    batch = rollout(mdp, policy, steps=60_000, seed=6)
    _, returns = gae_on(batch, np.zeros(mdp.R.shape[0]), leak, mdp.gamma, lam=1.0)
    returns, states = returns.numpy()[:-200], batch['states'][:-200]      # drop the cut-off tail
    V = policy_value(mdp, policy, leak)
    for s in range(mdp.R.shape[0]):
        sample = returns[states == s]
        # returns from one long rollout are correlated, so allow 8 naive standard errors
        assert abs(sample.mean() - V[s]) < 8 * sample.std() / np.sqrt(len(sample))


def test_the_full_leak_targets_are_not_the_episodic_value():
    """The same data as above tells the two problems apart, so the check has teeth."""
    mdp = random_mdp(seed=4)
    policy = random_policy(mdp, seed=5)
    batch = rollout(mdp, policy, steps=60_000, seed=6)
    _, returns = gae_on(batch, np.zeros(mdp.R.shape[0]), 1.0, mdp.gamma, lam=1.0)
    returns, states = returns.numpy()[:-200], batch['states'][:-200]
    episodic = policy_value(mdp, policy, 0.0)
    gaps = [abs(returns[states == s].mean() - episodic[s]) / (returns[states == s].std() / np.sqrt((states == s).sum()))
            for s in range(mdp.R.shape[0])]
    assert max(gaps) > 15


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('leak', (0.3, 0.7, 1.0))
def test_the_leak_adds_a_fresh_start_bonus_at_every_ending(seed, leak):
    """V_leak(s) = V_episodic(s) + leak * E[gamma^T | s] * V_leak(start)."""
    mdp = random_mdp(seed)
    policy = random_policy(mdp, seed + 100)
    V = policy_value(mdp, policy, leak)
    bonus = leak * ending_discount(mdp, policy) * (mdp.mu0 @ V)
    np.testing.assert_allclose(V, policy_value(mdp, policy, 0.0) + bonus, atol=1e-9)


@pytest.mark.parametrize('seed', range(5))
def test_a_constant_reward_gives_every_policy_the_same_value_at_full_leak(seed):
    mdp = random_mdp(seed, reward=1.0)
    for policy_seed in range(3):
        V = policy_value(mdp, random_policy(mdp, policy_seed), leak=1.0)
        np.testing.assert_allclose(V, 1.0 / (1.0 - mdp.gamma), atol=1e-9)


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('leak', (0.5, 0.9, 0.99))
def test_below_full_leak_a_constant_reward_keeps_its_best_policy(seed, leak):
    """Surviving longer stays optimal for any leak below 1. Only the size of the advantage
    shrinks, so the best policy of the episodic problem is still the best one."""
    mdp = random_mdp(seed, reward=1.0)
    episodic_best, _ = optimal(mdp, leak=0.0)
    _, best_value = optimal(mdp, leak)
    np.testing.assert_allclose(policy_value(mdp, np.eye(mdp.R.shape[1])[episodic_best], leak), best_value, atol=1e-8)
    assert best_value.max() < 1.0 / (1.0 - mdp.gamma)                    # and its value is not yet flat


@pytest.mark.parametrize('sprint_reward, gamma', [(10.0, 0.98), (25.0, 0.98), (5.0, 0.99)])
def test_sprint_or_cruise_flips_at_the_predicted_leak(sprint_reward, gamma):
    mdp = sprint_or_cruise(sprint_reward, gamma)
    c_star = sprint_threshold(sprint_reward, gamma)
    assert 0.0 < c_star < 1.0
    cruise, sprint = 0, 1
    assert optimal(mdp, c_star - 0.01)[0][0] == cruise
    assert optimal(mdp, c_star + 0.01)[0][0] == sprint
    assert optimal(mdp, 0.0)[0][0] == cruise                             # the real task says cruise


def test_with_equal_rewards_sprinting_only_ties_at_full_leak():
    """Sprint reward 1 is the constant-reward case: the threshold sits exactly at leak 1."""
    assert sprint_threshold(1.0, 0.98) == pytest.approx(1.0)
    Q = action_values(sprint_or_cruise(1.0, 0.98), policy_value(sprint_or_cruise(1.0, 0.98), np.array([[0.5, 0.5]]), 1.0), 1.0)
    assert Q[0, 0] == pytest.approx(Q[0, 1])


def gae_keeping(channel: str, batch: dict, values: np.ndarray, leak: float, gamma: float, lam: float):
    """`gae_on` with one of the leak's two channels kept, split by the trainer's own function."""
    v = torch.tensor(values)
    rewards, dones, last_done = keep_channel(
        channel, batch['rewards'], v[batch['states']], batch['dones'] * (1.0 - leak), v[batch['last_state']],
        batch['last_done'] * (1.0 - leak), batch['dones'] * leak, batch['last_done'] * leak, gamma)
    return compute_gae(rewards, v[batch['states']], dones, v[batch['last_state']], last_done, gamma, lam)[0].numpy()


def by_pair(mdp: ResetMDP, batch: dict, x: np.ndarray):
    """(state, action, the values of x at the steps where that pair was taken), tail dropped."""
    s, a, x = batch['states'][:-200], batch['actions'][:-200], x[:-200]
    return [(i, j, x[(s == i) & (a == j)]) for i in range(mdp.R.shape[0]) for j in range(mdp.R.shape[1])]


def test_the_value_channel_alone_changes_the_problem_being_solved():
    """With the reset problem's own value as critic, the value channel's advantages average to
    that problem's advantages. So the change of objective comes through this channel. Every
    step pays 2 more than in the other tests, so a fresh start is worth a lot and the two
    problems' advantages are far apart."""
    mdp = random_mdp(seed=7)
    mdp.R = mdp.R + 2.0
    policy = random_policy(mdp, seed=8)
    batch = rollout(mdp, policy, steps=60_000, seed=9)
    V = policy_value(mdp, policy, leak=1.0)
    A_reset = action_values(mdp, V, 1.0) - V[:, None]
    A_episodic = action_values(mdp, policy_value(mdp, policy, 0.0), 0.0) - policy_value(mdp, policy, 0.0)[:, None]
    far = 0.0
    for s, a, sample in by_pair(mdp, batch, gae_keeping('value', batch, V, 1.0, mdp.gamma, lam=0.95)):
        se = sample.std() / np.sqrt(len(sample))
        assert abs(sample.mean() - A_reset[s, a]) < 8 * se
        far = max(far, abs(sample.mean() - A_episodic[s, a]) / se)
    assert far > 15                                                       # and they are not the episodic ones


def test_the_trace_channel_alone_adds_noise_and_no_bias_when_the_critic_is_right():
    """Each advantage carried back from the next episode averages to zero given where that
    episode starts, if the critic is the true episodic value. So the trace channel leaves the
    expected advantage alone and only widens its spread. With a wrong critic this no longer
    holds exactly."""
    mdp = random_mdp(seed=7)
    policy = random_policy(mdp, seed=8)
    batch = rollout(mdp, policy, steps=60_000, seed=9)
    V = policy_value(mdp, policy, leak=0.0)
    A_episodic = action_values(mdp, V, 0.0) - V[:, None]
    correct = by_pair(mdp, batch, gae_keeping('both', batch, V, 0.0, mdp.gamma, lam=0.95))
    leaking = by_pair(mdp, batch, gae_keeping('trace', batch, V, 1.0, mdp.gamma, lam=0.95))
    for (s, a, clean), (_, _, noisy) in zip(correct, leaking):
        assert abs(noisy.mean() - A_episodic[s, a]) < 8 * noisy.std() / np.sqrt(len(noisy))
        assert noisy.var() > clean.var()
