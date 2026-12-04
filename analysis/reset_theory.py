"""
What PPO optimises when its done flag leaks at a reset.

The bug in this project cleared the done flag after `env.reset()`, so the last step of an
episode bootstrapped from the first state of the next one. Write the flag GAE sees after an
episode end as `1 - leak`: leak 0 is the correct trainer, leak 1 is the bug, and anything in
between mixes the two.

GAE with that flag is ordinary GAE on a different problem. In that problem an ending is a
transition to a start state, and the discount on that one transition is `gamma * leak` in
place of 0. This is White's transition-based discount (ICML 2017) with one number changed.
Everything below is exact linear algebra for that problem on a tabular MDP. `tests/
test_reset_theory.py` checks that the study's own `compute_gae` agrees with it.

Four consequences, each a function or a test here:

1. Fresh-start bonus. For any policy,
       V_leak(s) = V_episodic(s) + leak * E[gamma^T | s] * V_leak(start)
   where T is the number of steps until the episode ends. The leak pays the value of a fresh
   start at every ending, discounted by how far away the ending is. So it rewards ending
   sooner when a fresh start is worth something positive, and ending later when it is
   negative.

2. Constant reward. If every step pays the same reward r, then at leak 1 every policy has
   value r / (1 - gamma): surviving longer earns nothing. For any leak below 1 the best policy
   is unchanged and only the size of its advantage shrinks.

3. A threshold. Where ending the episode pays more now than carrying on (`sprint_or_cruise`),
   the best policy flips at a leak that can be written down (`sprint_threshold`).

4. Two channels. At an ending the leak gives the last step two things from the next
   episode: `leak * gamma * V(start)` in its TD error, and `leak * gamma * lambda` times the
   next episode's advantage. The first is what changes the problem (points 1 to 3 follow from
   it alone). The second averages to zero when the critic is right, so it adds noise to the
   advantage and no bias. `benchmarks.train.keep_channel` separates them.

These are statements about which policy is best and what the critic is regressed onto. They
are not a proof of what PPO converges to.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ResetMDP:
    """A tabular episodic problem.

    P[s, a, s2]  probability of moving to s2 without the episode ending
    term[s, a]   probability that the episode ends on this step; P[s, a].sum() + term[s, a] == 1
    R[s, a]      expected reward of the step, whether or not it ends the episode
    mu0[s]       start-state distribution
    """
    P: np.ndarray
    R: np.ndarray
    term: np.ndarray
    mu0: np.ndarray
    gamma: float


def _under(policy: np.ndarray, mdp: ResetMDP):
    """(state-to-state matrix, per-state reward, per-state ending probability) under a policy
    given as an (S, A) array of action probabilities."""
    return (np.einsum('sa,sat->st', policy, mdp.P), (policy * mdp.R).sum(1), (policy * mdp.term).sum(1))


def policy_value(mdp: ResetMDP, policy: np.ndarray, leak: float) -> np.ndarray:
    """V(s) of `policy` when an ending continues to a start state at discount gamma * leak."""
    P_pi, r_pi, end_pi = _under(policy, mdp)
    step = P_pi + leak * np.outer(end_pi, mdp.mu0)
    return np.linalg.solve(np.eye(len(r_pi)) - mdp.gamma * step, r_pi)


def action_values(mdp: ResetMDP, V: np.ndarray, leak: float) -> np.ndarray:
    """Q(s, a) given state values V."""
    return mdp.R + mdp.gamma * (mdp.P @ V + leak * mdp.term * (mdp.mu0 @ V))


def ending_discount(mdp: ResetMDP, policy: np.ndarray) -> np.ndarray:
    """E[gamma^T | s], where the episode ends on the T-th step from s (T >= 1)."""
    P_pi, _, end_pi = _under(policy, mdp)
    return np.linalg.solve(np.eye(len(end_pi)) - mdp.gamma * P_pi, mdp.gamma * end_pi)


def optimal(mdp: ResetMDP, leak: float) -> tuple[np.ndarray, np.ndarray]:
    """(best action per state, its value) by policy iteration."""
    S, A = mdp.R.shape
    best = np.zeros(S, dtype=int)
    while True:
        V = policy_value(mdp, np.eye(A)[best], leak)
        Q = action_values(mdp, V, leak)
        # keep the current action unless another is strictly better, so ties cannot cycle
        improved = np.where(Q.max(1) > Q[np.arange(S), best] + 1e-12, Q.argmax(1), best)
        if (improved == best).all():
            return best, V
        best = improved


def sprint_or_cruise(sprint_reward: float, gamma: float) -> ResetMDP:
    """One state, two actions. Cruise (action 0) pays 1 and the episode carries on. Sprint
    (action 1) pays `sprint_reward` and ends it."""
    return ResetMDP(P=np.array([[[1.0], [0.0]]]), R=np.array([[1.0, sprint_reward]]),
                    term=np.array([[0.0, 1.0]]), mu0=np.array([1.0]), gamma=gamma)


def sprint_threshold(sprint_reward: float, gamma: float) -> float:
    """The leak above which sprinting beats cruising in `sprint_or_cruise`.

    Always cruising is worth 1 / (1 - gamma). Always sprinting is worth
    sprint_reward / (1 - gamma * leak). They are equal at the value returned. Below 0 means
    sprinting already wins in the real task; above 1 means it never wins.
    """
    return (1.0 - sprint_reward * (1.0 - gamma)) / gamma
