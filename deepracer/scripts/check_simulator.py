"""
60-second integration sanity check for v2.

Starts the simulator, runs env.reset + 50 random env.step calls through the
full pipeline (transforms → frame stack → agent forward → reward function),
and asserts:
  1. Reward function loaded the racing line for the current track
     (which track matched, how many waypoints).
  2. Racing-line lookup fires on at least one step
     (counter: invoked N/50; centerline-fallback only if WORLD_NAME unset).
  3. Agent forward pass produces 15-dim logits without shape errors
     (every step).
  4. Frame stack rolls correctly across 50 steps
     (stacked obs differs after the rolling window has fully refreshed).
  5. Reward stays in a sane range:
       no NaN, no negative, no value > ~25, min >= 1e-3 (off-track floor).

Important: deepracer_gym binds the reward function at import time via
    `from configs.reward_function import reward_function as DEFAULT_REWARD_FUNCTION`
so monkey-patching `reward_function` after the env is built has no effect on
the env's actual reward calls. Instead, we patch the inner helper
`configs.reward_function._racing_line_match` (which is resolved dynamically
inside the reward function body) to count how many env.step calls actually
reached the racing-line branch. Reward values are observed directly from
env.step's return.

Skips checkpointing and TensorBoard. Cleans up the sim container at the end.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

# allow imports from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force the racing-line lookup to use the wide track for this check.
TRACK = 'reInvent2019_wide'
os.environ['WORLD_NAME'] = TRACK

from src.agents import PPOAgent  # noqa: E402
from src.transforms import (  # noqa: E402
    FrameStack,
    STACKED_OBS_FLATTEN_SHAPE,
)
from src.utils import make_environment, set_seed  # noqa: E402
import configs.reward_function as reward_module  # noqa: E402


# ----- racing-line invocation counter ---------------------------------- #
# `_racing_line_match` is looked up via module globals on every call inside
# `reward_function`, so rebinding it on the module object DOES take effect.
_orig_racing_line_match = reward_module._racing_line_match
_racing_line_invocations = {'count': 0}


def _counted_racing_line_match(params, racing_line, center_r):
    _racing_line_invocations['count'] += 1
    return _orig_racing_line_match(params, racing_line, center_r)


reward_module._racing_line_match = _counted_racing_line_match


def restart_sim() -> None:
    print(f'  starting sim on {TRACK} ...', flush=True)
    subprocess.run(
        ['bash', 'scripts/restart_deepracer.sh', '-W', TRACK],
        check=True,
    )


def cleanup_sim() -> None:
    print('  cleanup: stopping sim container ...', flush=True)
    try:
        subprocess.run(
            ['bash', 'scripts/stop_deepracer.sh'],
            check=False, timeout=30,
        )
    except Exception as exc:
        print(f'    (cleanup non-fatal error: {exc})', flush=True)


def main() -> int:
    print('=== v2 integration sanity check (50 random steps) ===\n', flush=True)
    fail = []

    def check(label, ok):
        status = 'OK' if ok else 'FAIL'
        print(f'  [{status}] {label}', flush=True)
        if not ok:
            fail.append(label)

    # ---- 1. Racing line loads ----------------------------------------- #
    rl = reward_module._load_racing_line(TRACK)
    check(f'1a. racing line loaded for {TRACK!r}', rl is not None)
    n_waypoints = 0
    if rl is not None:
        n_waypoints = len(rl['target_lane'])
        print(f'        loaded {n_waypoints} waypoints', flush=True)
        check('1b. waypoint count plausible (50–500)',
              50 <= n_waypoints <= 500)

    # ---- start sim ---------------------------------------------------- #
    set_seed(42)
    try:
        restart_sim()
    except subprocess.CalledProcessError as exc:
        print(f'\nFAIL: could not start sim: {exc}', flush=True)
        return 1

    env = None
    rewards: list[float] = []
    try:
        # Some sims need a moment after restart before zmq is ready.
        time.sleep(2)
        env = make_environment('deepracer-v0')
        n_actions = env.action_space.n
        check('1c. env action_space.n == 15', n_actions == 15)

        frame_stack = FrameStack()
        obs_dim = frame_stack.stacked_dim
        agent = PPOAgent(obs_dim=obs_dim, n_actions=n_actions)

        observation, info = env.reset()
        next_obs = torch.as_tensor(frame_stack.reset(observation),
                                   dtype=torch.float32)

        # Capture stacked obs at strategic checkpoints to verify rolling.
        snapshot_initial = next_obs.clone()
        snapshot_after_full_window = None  # filled at step 4 (5th obs in window)

        # ---- 50 random actions --------------------------------------- #
        n_steps = 50
        all_logits_15 = True
        bad_logit_shape = None
        any_negative_reward = False
        any_nan_reward = False
        any_huge_reward = False
        episode_resets = 0

        for step_idx in range(n_steps):
            with torch.no_grad():
                _, _, _, _ = agent.get_action_and_value(next_obs.unsqueeze(0))
                latent = agent._encode(next_obs.unsqueeze(0))
                logits = agent.actor(latent)
            if tuple(logits.shape) != (1, 15):
                all_logits_15 = False
                bad_logit_shape = tuple(logits.shape)
                break

            action = int(torch.randint(low=0, high=n_actions, size=(1,)).item())
            obs_np, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))

            # roll the frame stack
            if terminated or truncated:
                episode_resets += 1
                obs_np, info = env.reset()
                next_obs = torch.as_tensor(frame_stack.reset(obs_np),
                                           dtype=torch.float32)
            else:
                next_obs = torch.as_tensor(frame_stack.step(obs_np),
                                           dtype=torch.float32)

            # After 4 distinct env steps, the rolling window has fully
            # cycled past the initial observation.
            if step_idx == 3:
                snapshot_after_full_window = next_obs.clone()

            if reward != reward:  # NaN
                any_nan_reward = True
            if reward < 0:
                any_negative_reward = True
            if reward > 25:
                any_huge_reward = True

        # ---- 3. Agent forward 15-dim ---------------------------------- #
        if all_logits_15:
            check('3. agent forward produced (1, 15) logits on every step', True)
        else:
            print(f'        first bad logits shape: {bad_logit_shape}',
                  flush=True)
            check('3. agent forward produced (1, 15) logits on every step', False)

        # ---- 4. Frame stack rolls ------------------------------------- #
        roll_diff = (
            snapshot_after_full_window is not None
            and not torch.allclose(snapshot_initial, snapshot_after_full_window)
        )
        check('4. frame stack rolls (stacked obs differs after full window)',
              roll_diff)

        # ---- 2. Racing-line invocation -------------------------------- #
        rl_count = _racing_line_invocations['count']
        # Off-track frames don't reach the racing-line branch (early-return at
        # 1e-3). Total reward calls equals len(rewards) — racing-line
        # invocations + off-track frames should sum to that.
        floor_count = sum(1 for r in rewards if r <= 1e-3 + 1e-9)
        on_track_calls = len(rewards) - floor_count
        print(f'\n        env.step calls: {len(rewards)}', flush=True)
        print(f'        racing_line_match invoked: {rl_count}', flush=True)
        print(f'        off-track / floor frames:  {floor_count}', flush=True)
        print(f'        on-track frames:           {on_track_calls}', flush=True)
        check('2a. racing-line lookup fired on at least one step', rl_count >= 1)
        check('2b. all on-track frames hit racing-line branch',
              rl_count >= on_track_calls)

        # ---- 5. Reward sanity ----------------------------------------- #
        if rewards:
            min_seen = min(rewards)
            max_seen = max(rewards)
            print(f'\n        reward range: [{min_seen:.4f}, {max_seen:.4f}]  '
                  f'over {len(rewards)} calls', flush=True)
            check('5a. no NaN reward', not any_nan_reward)
            check('5b. no negative reward', not any_negative_reward)
            check('5c. no reward > 25', not any_huge_reward)
            check('5d. min reward >= 1e-3 (off-track floor)',
                  min_seen >= 1e-3 - 1e-9)
        else:
            check('5. at least one reward observed', False)

        if episode_resets:
            print(f'        ({episode_resets} episode reset(s) during run)',
                  flush=True)

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        cleanup_sim()

    print('\n=== summary ===', flush=True)
    if fail:
        print(f'FAIL: {len(fail)} check(s) failed.', flush=True)
        for f in fail:
            print(f'  - {f}', flush=True)
        return 1
    print('PASS: v2 integration sanity check clean.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
