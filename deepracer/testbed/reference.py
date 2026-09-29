"""
Full-information reference for the testbed's normalised-distance endpoint
(Revision 8 spec §4.2, as amended in §0.6).

Speed envelope: E(x) is the largest speed at x from which braking at the
slowest tier never exceeds a downstream corner limit. It is found by binary
search, with braking feasibility checked by forward simulation. The greedy
reference commands the fastest tier whose next state stays under the
envelope, minus a safety margin.

With noise, the reference is the best, over a margin grid, of the mean
credited distance over 16 noise draws. This is the standard forward-backward
construction for minimum-time driving under speed limits. It is a heuristic
optimum; the gate report checks that no best-found class policy beats it by
more than 2%.

Margin grid (pre-freeze amendment, §0.6): margins are m*u for m in
MARGIN_UNITS, where u = sigma / sqrt(1 - inertia**2) is the stationary
standard deviation of speed noise under per-step feedback (at inertia=0,
u = sigma). A fixed {0,1,2,3}*sigma grid was found in review to be far too
small at inertia=0.96: full braking there sheds only ~4% of excess speed per
step, so noise routinely pushes the car outside the envelope before it can
brake back under it, and the reference crashed on most noisy tracks. Scaling
the grid by u accounts for how slowly a high-inertia car can shed speed.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import G, SPEED_TIERS
from testbed.env import TestbedConfig
from testbed.track import make_random_track

DX = 0.1
BRAKE_STEPS = 120
SEARCH_ITERS = 24
TIERS = np.asarray(SPEED_TIERS, dtype=np.float64)
MARGIN_UNITS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)


def track_limits(track: np.ndarray, mu: float) -> np.ndarray:
    safe_c = np.where(track > 0, track, 1.0)
    return np.where(track > 0, np.sqrt(mu * G / safe_c), np.inf)


def _braking_is_safe(limits: np.ndarray, x0: np.ndarray, v0: np.ndarray, inertia: float) -> np.ndarray:
    n_cells = limits.shape[0]
    x, v = x0.copy(), v0.copy()
    ok = v <= limits[x.astype(np.int64)]
    a = 1.0 - inertia
    for _ in range(BRAKE_STEPS):
        v = np.maximum(0.0, v + a * (TIERS[0] - v))
        x = np.minimum(x + v, n_cells - 1)
        ok &= v <= limits[x.astype(np.int64)]
    return ok


def speed_envelope(limits: np.ndarray, inertia: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(0.0, limits.shape[0] - 1, DX)
    top = np.full_like(xs, TIERS[-1] + 0.5)          # headroom for noise
    lo, hi = np.zeros_like(xs), top.copy()
    top_safe = _braking_is_safe(limits, xs, top, inertia)
    for _ in range(SEARCH_ITERS):
        mid = 0.5 * (lo + hi)
        safe = _braking_is_safe(limits, xs, mid, inertia)
        lo = np.where(safe, mid, lo)
        hi = np.where(safe, hi, mid)
    return xs, np.where(top_safe, top, lo)


def _envelope_at(xs: np.ndarray, E: np.ndarray, xq: np.ndarray) -> np.ndarray:
    i = np.clip((xq / DX).astype(np.int64), 0, len(xs) - 1)
    j = np.minimum(i + 1, len(xs) - 1)
    return np.minimum(E[i], E[j])


def greedy_actions(limits, xs, E, x, v, inertia, margin) -> np.ndarray:
    """`margin` may be a scalar (applied to every row) or an array broadcast
    against `x`/`v` (one margin per row, e.g. one per rollout when batching
    several safety margins together in `reference_detail`)."""
    n_cells = limits.shape[0]
    a = 1.0 - inertia
    act = np.zeros(x.shape[0], dtype=np.int64)
    chosen = np.zeros(x.shape[0], dtype=bool)
    for k in range(len(TIERS) - 1, -1, -1):
        v2 = np.maximum(0.0, v + a * (TIERS[k] - v))
        x2 = np.minimum(x + v2, n_cells - 1)
        ok = ~chosen & (v2 + margin <= _envelope_at(xs, E, x2))
        act = np.where(ok, k, act)
        chosen |= ok
    return act


def reference_detail(cfg: TestbedConfig, episode_seed: int, n_noise: int = 16,
                     margin_units: tuple[float, ...] = MARGIN_UNITS) -> dict:
    """Full breakdown of the reference computation on one track.

    All margins are batched into a single rollout of n_margins * n_noise
    rows (one per-row margin, broadcast through `greedy_actions`), so each
    margin's result is bit-identical to running that margin alone -- the
    rows never interact.
    """
    track = make_random_track(np.random.default_rng([episode_seed, 0]), cfg.length,
                              cfg.mean_corner_spacing, limit_range=tuple(cfg.limit_range),
                              first_severe_corner_at=cfg.first_severe_corner_at, mu=cfg.mu)
    limits = track_limits(track, cfg.mu)
    xs, E = speed_envelope(limits, cfg.inertia)
    sigma, T, a = cfg.speed_noise_sigma, cfg.max_episode_steps, 1.0 - cfg.inertia
    if sigma > 0:
        noise = np.stack([np.random.default_rng([episode_seed, 2, i]).normal(0.0, sigma, T)
                          for i in range(n_noise)])
        u = sigma / np.sqrt(1.0 - cfg.inertia ** 2)
        margin_values = [m * u for m in margin_units]
    else:
        noise, margin_values = np.zeros((1, T)), [0.0]
    rows_per_margin = noise.shape[0]
    n_margins = len(margin_values)
    noise_full = np.tile(noise, (n_margins, 1))
    margin_full = np.repeat(np.asarray(margin_values, dtype=np.float64), rows_per_margin)
    n = n_margins * rows_per_margin
    x, v, alive = np.zeros(n), np.zeros(n), np.ones(n, dtype=bool)
    for t in range(T):
        act = greedy_actions(limits, xs, E, x, v, cfg.inertia, margin_full)
        v_new = np.maximum(0.0, v + a * (TIERS[act] - v))
        v_new = np.maximum(0.0, v_new + noise_full[:, t])
        x_new = np.minimum(x + v_new, cfg.length - 1)
        crash = alive & (v_new > limits[x_new.astype(np.int64)])
        x = np.where(alive & ~crash, x_new, x)
        v = v_new
        alive &= ~crash
    per_margin = x.reshape(n_margins, rows_per_margin).mean(axis=1)
    best_margin_index = int(np.argmax(per_margin))
    return {
        'best': float(per_margin[best_margin_index]),
        'best_margin_index': best_margin_index,
        'per_margin': [float(d) for d in per_margin],
    }


def reference_distance(cfg: TestbedConfig, episode_seed: int, n_noise: int = 16,
                       margins: tuple[float, ...] = MARGIN_UNITS) -> float:
    return reference_detail(cfg, episode_seed, n_noise=n_noise, margin_units=margins)['best']


def reference_distances(cfg: TestbedConfig, seeds) -> np.ndarray:
    return np.array([reference_distance(cfg, int(s)) for s in seeds])
