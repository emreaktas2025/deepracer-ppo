"""
Instrument-validity gate for the Revision 8 testbed (spec §4.2): the declared
search grid, G1-G5, and the T5 predictions derived from ceilings.

Why a best-found blind ceiling can be trusted for G1: the ceilings are
lower bounds from one optimiser (ceiling.py). If that optimiser were too
weak it would understate every class. G1 (blind <= 0.75) would then pass
falsely, but G2 (ordered k=2 >= 0.90) and G3 (sighted >= 0.90) would fail,
because they need the same optimiser to find near-optimal policies on the
neighbouring classes. A passing gate therefore certifies the optimiser too.

The search grid's ray counts (spec §0.6 amendment) are {52, 64}, not the
original {12, 16}: §4.1 already requires the observation horizon to let a
sighted agent brake from top speed to the slowest tier, which takes ~48
cells at inertia=0.96, so 12/16 rays violated the spec's own requirement.
52 = 48 + noise headroom; 64 is the next step up.

Nested-observation dominance (spec §0.6, final-review ruling I2): the rays
are the curvature of the next N cells and the tracks are prefix-identical
across ray counts (tests/test_testbed_dominance.py), so a rays-64 policy can
ignore its last 12 rays and play the best rays-52 policy. Since ceilings are
best-found lower bounds, the rays-52 ceiling is a valid lower bound at rays 64
as well. `dominated_ceilings` applies this to every class ceiling; gates, T5
predictions and the reference check all use the dominated values. R^2 values
are descriptive kNN statistics, not ceilings, and are never dominated.
"""
from __future__ import annotations

from testbed.env import TestbedConfig, required_length
from testbed.observation import NUM_RAYS

BASE_V8: dict = dict(
    random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta', cap_mode='timeout',
    max_episode_steps=400, inertia=0.96, limit_range=(0.55, 1.15),
    include_velocity=False, num_frames=1, reward_scale=0.01,
)
THRESHOLDS: dict = dict(G1_blind_max=0.75, G2_k2_min=0.90, G3_sighted_min=0.90,
                        G4_ceiling_tol=0.03, G4_r2_tol=0.05, G5_inertia0_min=0.90)
# Lexicographic: smallest sigma, then widest spacing, then fewest rays (spec §4.2).
SEARCH_GRID: list[dict] = [
    dict(speed_noise_sigma=s, mean_corner_spacing=sp, num_rays=r)
    for s in (0.01, 0.02, 0.04) for sp in (80.0, 40.0) for r in (52, 64)
]
T5_INERTIAS: tuple[float, ...] = (0.0, 0.75, 0.96)
T5_PRESENT_GAP, T5_ABSENT_GAP = 0.10, 0.03
CEILING_RULE = 'nested-observation dominance (§0.6)'


def v8_config(**overrides) -> TestbedConfig:
    d = {**BASE_V8, **overrides}
    d['limit_range'] = tuple(d['limit_range'])
    d['length'] = required_length(d['max_episode_steps'], d.get('num_rays', NUM_RAYS))
    return TestbedConfig(**d)


def config_id(overrides: dict) -> str:
    return (f"sigma{overrides['speed_noise_sigma']:g}_spacing{overrides['mean_corner_spacing']:g}"
            f"_rays{overrides['num_rays']}")


def _is_ceiling(key: str) -> bool:
    return not key.startswith('r2')


def dominated_ceilings(evaluated: list[tuple[dict, dict]]) -> list[dict]:
    """Nested-observation dominance, a pure function. `evaluated` holds
    (overrides, ceilings) pairs, one per evaluated configuration. For each
    configuration (sigma, spacing, R) and each class ceiling it carries, the
    dominated ceiling is the max of that class's raw ceiling over evaluated
    configurations with the same sigma and spacing and num_rays <= R that
    carry the class. Keys starting with 'r2' are not ceilings and pass
    through unchanged. Returns one new dict per input, in input order."""
    def group(ov):
        return float(ov['speed_noise_sigma']), float(ov['mean_corner_spacing'])

    out = []
    for ov, ceilings in evaluated:
        pool = [c for o, c in evaluated
                if group(o) == group(ov) and int(o['num_rays']) <= int(ov['num_rays'])]
        out.append({k: (max(c[k] for c in pool if k in c) if _is_ceiling(k) else v)
                    for k, v in ceilings.items()})
    return out


def evaluate_gates(c: dict) -> dict:
    t = THRESHOLDS
    g = {
        'G1': c['blind_k1'] <= t['G1_blind_max'],
        'G2': c['ordered_k2'] >= t['G2_k2_min'],
        'G3': c['sighted_k1'] >= t['G3_sighted_min'],
        'G4': (abs(c['repeated_k4'] - c['blind_k1']) <= t['G4_ceiling_tol']
               and abs(c['r2_repeated_k4'] - c['r2_blind_k1']) <= t['G4_r2_tol']),
        'G5': c['blind_k1_inertia0'] >= t['G5_inertia0_min'],
    }
    g = {k: bool(v) for k, v in g.items()}
    g['passed'] = all(g.values())
    return g


def t5_predictions(ceilings_by_inertia: dict) -> dict:
    out = {}
    for inertia, c in ceilings_by_inertia.items():
        gap = c['ordered_k4'] - c['blind_k1']
        out[inertia] = ('present' if gap >= T5_PRESENT_GAP
                        else 'absent' if gap < T5_ABSENT_GAP else 'descriptive')
    return out
