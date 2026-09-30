"""
The controlled testbed: a minimal racing MDP that manufactures the DeepRacer
pathology on purpose (study design §4).

Every study switch — velocity observability, frame depth, shuffling, inertia,
corner distance, reward form, the episode step cap — is configuration on
TestbedConfig, never a code path, so a cell is a config and nothing else
varies between cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.framestack import StackBuffer
from testbed.dynamics import SPEED_TIERS, is_crash, step_speed
from testbed.observation import NUM_RAYS, observation_dim, observe
from testbed.track import make_random_track, make_track


def required_length(max_episode_steps: int, num_rays: int) -> int:
    """Revision 8 (spec §0.6): the shortest track the fastest car cannot finish within the cap."""
    return math.ceil(max(SPEED_TIERS) * max_episode_steps) + num_rays + 2


@dataclass
class TestbedConfig:
    # Revision 3 (spec §0, §4): first_corner_at must be far enough out that
    # the car has actually reached cruising speed by the time it arrives --
    # ~60 cells at inertia=0.96 -- or braking is easy regardless of whether
    # velocity is observable (Revision 2's defect). 100 clears that with
    # margin.
    length: int = 400
    first_corner_at: int = 100
    corner_radius: float = 0.1
    inertia: float = 0.96
    include_velocity: bool = False
    num_frames: int = 1
    shuffle_frames: bool = False
    mu: float = 1.0
    reward: str = 'absolute'     # 'absolute' (v2 form) or 'ratio' (v1 form)
    seed: int = 0
    # Revision 6 (spec §0): 500 (40% slack over the ~358-step fastest
    # traverse) let a learned policy dawdle just below the corner's limit
    # speed, nearly finish, and never risk a crash -- crash_rate was
    # 0.00-0.01 across all 170 cells of the Revision 5 grid [observed]. 400
    # (12% slack) forces an average of ~1.0 cells/step against the 1.2
    # top tier, restoring "arrive fast and brake" as the only way to finish
    # in time. A crawler still truncates unfinished (~824 steps needed at
    # the slowest tier).
    max_episode_steps: int = 400
    # T3's third route to recovering velocity (study design §5.1): a genuine
    # recurrent hidden state carried across the whole episode, as opposed to
    # a bounded stacking window. This is an architecture switch rather than a
    # physical environment parameter, but it lives here so a sweep cell stays
    # a single (cell_id, TestbedConfig, seed) tuple (S1) instead of a second,
    # parallel "policy kind" argument threaded everywhere a cell is passed
    # around. train.py dispatches on it; the environment itself is unaffected.
    policy: str = 'mlp'          # 'mlp' or 'gru'

    # Revision 8 (spec §4.1). Every default reproduces Revisions 1-7 exactly
    # (tests/test_testbed_legacy_golden.py).
    num_rays: int = NUM_RAYS
    ray_scale: float = 1.0
    texture_period: float | None = None
    stack_mode: str | None = None      # None: 'shuffled' if shuffle_frames else 'ordered'

    random_track: bool = False
    mean_corner_spacing: float = 60.0
    limit_range: tuple[float, float] = (0.55, 1.15)
    first_severe_corner_at: int | None = None
    speed_noise_sigma: float = 0.0
    cap_mode: str = 'terminal'     # 'terminal' (Revisions 1-7) | 'timeout' (Revision 8: bootstrap at the cap)
    # Revision 8 (spec §0.6): legacy default 1.0 reproduces Revisions 1-7
    # exactly; Revision 8's base config uses 0.01 so the value gradient does
    # not swamp the policy gradient under PPO's shared gradient clip.
    reward_scale: float = 1.0

    # Not a pytest test class — it just happens to start with "Test". Silences
    # PytestCollectionWarning without renaming the (already widely-used) class.
    __test__ = False


class RacingTestbedEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, cfg: TestbedConfig):
        super().__init__()
        if cfg.reward not in ('absolute', 'ratio', 'delta'):
            raise ValueError(f"reward must be 'absolute', 'ratio' or 'delta', got {cfg.reward}")
        if cfg.cap_mode not in ('terminal', 'timeout'):
            raise ValueError(f"cap_mode must be 'terminal' or 'timeout', got {cfg.cap_mode}")
        if cfg.reward_scale <= 0:
            raise ValueError(f'reward_scale must be > 0, got {cfg.reward_scale}')
        if cfg.speed_noise_sigma > 0 and not cfg.random_track:
            raise ValueError('speed_noise_sigma > 0 requires random_track=True')
        if cfg.random_track and cfg.length < required_length(cfg.max_episode_steps, cfg.num_rays):
            raise ValueError(
                f'length must be >= required_length({cfg.max_episode_steps}, {cfg.num_rays}) = '
                f'{required_length(cfg.max_episode_steps, cfg.num_rays)} when random_track=True, '
                f'got {cfg.length}'
            )
        self.cfg = cfg
        self._per_frame_dim = observation_dim(
            cfg.include_velocity, cfg.num_rays, cfg.texture_period is not None
        )
        self._rng = np.random.default_rng(cfg.seed)
        self._stack = StackBuffer(
            per_frame_dim=self._per_frame_dim,
            num_frames=cfg.num_frames,
            shuffle=cfg.shuffle_frames,
            rng=self._rng,
            mode=cfg.stack_mode,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._stack.stacked_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(SPEED_TIERS))
        if cfg.random_track:
            self._track = np.zeros(cfg.length)     # placeholder until reset draws the episode track
        else:
            self._track = make_track(
                length=cfg.length,
                first_corner_at=cfg.first_corner_at,
                corner_radius=cfg.corner_radius,
                seed=cfg.seed,
            )
        self._position_f = 0.0
        self._position = 0
        self._speed = 0.0
        self._steps = 0
        self._return = 0.0
        self._episode_seed = None
        self._noise_seq = None
        self._distance = 0.0

    def _frame(self) -> np.ndarray:
        return observe(
            self._track, self._position, self._speed, self.cfg.include_velocity,
            num_rays=self.cfg.num_rays, ray_scale=self.cfg.ray_scale,
            texture_period=self.cfg.texture_period, position_f=self._position_f,
        )

    def _progress_pct(self) -> float:
        return 100.0 * self._position / self.cfg.length

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._stack.rng = self._rng
        if self.cfg.random_track:
            if options and 'episode_seed' in options:
                episode_seed = int(options['episode_seed'])
            else:
                episode_seed = int(self._rng.integers(0, 2**31 - 1))
            self._episode_seed = episode_seed
            self._track = make_random_track(
                np.random.default_rng([episode_seed, 0]),
                length=self.cfg.length, mean_spacing=self.cfg.mean_corner_spacing,
                limit_range=tuple(self.cfg.limit_range),
                first_severe_corner_at=self.cfg.first_severe_corner_at, mu=self.cfg.mu,
            )
            if self.cfg.speed_noise_sigma > 0:
                self._noise_seq = np.random.default_rng([episode_seed, 1]).normal(
                    0.0, self.cfg.speed_noise_sigma, size=self.cfg.max_episode_steps)
        self._position_f = 0.0
        self._position = 0
        self._speed = 0.0
        self._steps = 0
        self._return = 0.0
        self._distance = 0.0
        obs = self._stack.reset(self._frame())
        return obs, {'progress_pct': 0.0}

    def _reward(self, x_before: float) -> float:
        if self.cfg.reward == 'delta':
            return float(self._position_f - x_before)
        progress = self._progress_pct() / 100.0
        if self.cfg.reward == 'ratio':
            # v1 form: min(1, 2p/t), the reward the report blamed.
            return float(min(1.0, (progress / max(self._steps, 1)) * 200.0))
        return float(progress)

    def step(self, action: int):
        self._steps += 1
        self._speed = step_speed(
            speed=self._speed,
            target_speed=SPEED_TIERS[int(action)],
            inertia=self.cfg.inertia,
        )
        if self._noise_seq is not None:
            self._speed = max(0.0, self._speed + float(self._noise_seq[self._steps - 1]))
        x_before = self._position_f
        # Distance covered scales with speed, so carrying speed earns progress
        # and the agent faces a real trade-off against the corner. Advancing a
        # fixed cell per step would make the slowest tier trivially optimal and
        # velocity irrelevant — there would be no pathology left to study.
        self._position_f = min(
            self._position_f + self._speed, float(self.cfg.length - 1)
        )
        self._position = int(self._position_f)

        curvature = float(self._track[self._position])
        terminated = is_crash(self._speed, curvature, mu=self.cfg.mu)
        # The step cap (R2) truncates alongside the pre-existing end-of-track
        # truncation, on the same branch, so terminated/truncated stay
        # mutually exclusive: a crash always takes the `terminated` branch
        # regardless of how many steps have elapsed. Without a cap, a reward
        # paid per step makes crawling optimal (finding C2) -- the cap
        # restores "finishing beats dawdling" without touching either reward
        # function.
        reached_end = self._position >= self.cfg.length - 1
        hit_cap = self._steps >= self.cfg.max_episode_steps
        truncated = (not terminated) and (reached_end or hit_cap)
        # Revision 3 (spec §0): the two truncation causes now mean opposite
        # things for the testbed tier's primary endpoint (finish rate).
        # Reaching the end of the track is a finish, full stop -- if a
        # finish and the cap land on the same step, it is still a finish,
        # since the track was in fact completed. Hitting the cap without
        # reaching the end means the episode ran out the clock without
        # progressing that last stretch, which is not a finish even though
        # it is also a `truncated` (not `terminated`) exit.
        finished = truncated and reached_end
        # Only the step cap is a time-out (Revision 8 bootstraps through it);
        # reaching the end is a true terminal even when it lands on the cap step.
        capped = truncated and not reached_end

        reward = 0.0 if terminated else self._reward(x_before) * self.cfg.reward_scale
        self._return += reward
        self._distance += (0.0 if terminated else float(self._position_f - x_before))

        obs = self._stack.step(self._frame())
        info: dict = {'progress_pct': self._progress_pct(), 'capped': bool(capped)}
        if terminated or truncated:
            # `position`: the cell index the episode ended at -- required by
            # T4 (spec §0 Revision 4), which regresses mean *crash* position
            # (i.e. this value on the subset of episodes where `terminated`
            # is True) on `first_corner_at` and predicts slope ~= 1. Recorded
            # for every episode, not just crashes, since finishes and cap
            # truncations are informative positions too (a finish should sit
            # at length-1; a cap truncation short of it is a stalled crawl).
            info['episode'] = {
                'l': self._steps, 'r': self._return, 'finished': finished,
                'position': self._position,
                'distance': self._distance, 'track_seed': self._episode_seed,
            }
        return obs, reward, terminated, truncated, info
