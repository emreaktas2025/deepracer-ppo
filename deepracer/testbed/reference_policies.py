"""
Reference policies for the testbed's instrument-validity gate (study design
§5.0, §0 Revision 2).

Kept separate from `testbed/policy.py` (the trainable network) because this
policy is not something PPO learns -- it is a fixed, hand-written baseline the
*environment* must defeat. Any later change to an environment parameter
(inertia, corner radius, sensor horizon, speed tiers) re-runs the gate against
this same policy, so it is written once here and imported wherever the gate is
checked, rather than re-implemented per test.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import G, SPEED_TIERS
from testbed.observation import NUM_RAYS


class BlindReferencePolicy:
    """
    "Brake if any ray shows the corner, else full speed."

    This is deliberately the weakest policy that could plausibly survive: it
    is velocity-blind (never sees speed), acts on a single frame (never sees
    a stacked history), and is memoryless (carries no state between calls --
    `act` is a pure function of the observation passed to it). If a policy
    this simple survives the configured environment, the environment cannot
    be registering the effect the study exists to measure (§5.0).

    The corner-detection threshold is derived from physics, not fitted to any
    one track's corner radius: it is the curvature at which the *fastest*
    speed tier would exceed the curve's speed limit
    (`v = sqrt(mu * g / curvature)`). A ray reporting curvature at or above
    that threshold is reporting a corner the fast tier cannot take -- exactly
    the situation "brake if any ray shows the corner" is meant to detect --
    and the threshold moves correctly if `mu` or the speed tiers change.
    """

    def __init__(self, mu: float = 1.0):
        self.curvature_threshold = mu * G / SPEED_TIERS[-1] ** 2
        self.slow_action = 0
        self.fast_action = len(SPEED_TIERS) - 1

    def act(self, obs: np.ndarray) -> int:
        # The current frame's rays are always the first NUM_RAYS entries of
        # the observation, whether or not velocity is appended and whether or
        # not frames are stacked -- reading only this slice is what keeps the
        # policy velocity-blind and single-frame even if it is (mis)handed a
        # richer observation.
        rays = np.asarray(obs)[:NUM_RAYS]
        if np.any(rays >= self.curvature_threshold):
            return self.slow_action
        return self.fast_action
