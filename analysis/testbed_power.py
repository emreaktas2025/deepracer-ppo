"""
Testbed seed count (Revision 8 spec §4.5, amended in §0.6 twice).

Registered rule: n = SEED_CAP = 20 seeds per cell (user decision, 2026-09-30,
before the freeze, on instrument data only).

Why the cap. The original rule sized n only for 80% power to detect a 0.10
normalised-distance superiority difference (two-sample normal approximation,
alpha = 0.05 / 5 = Holm's first step for T3, the largest testbed family),
floored at 10 and capped at 20. At the learnability between-seed SD that gave
n = 10 (recorded as `n_superiority`, with `n_raw` the unfloored value). It
ignored the ±0.05 equivalence predictions (T2: k3, k4 ≈ k2; T3: repeated ≈ k1;
T5: absent at inertia 0), whose power at n = 10 is far below 0.80 (recorded as
`equivalence_power_at_n_superiority`). The SD is also estimated from only 5
sighted seeds, so tight sizing is fragile; the cap is used instead.

The family size is 5 although T3's actual Holm family is 3
({ordered_k4, sighted_k1, gru_k1} vs k=1, analysis.testbed_v8_verdicts):
sizing at 5 is conservative relative to 3 (final-review ruling I3).

Equivalence power (ruling I1): P(declare equivalent | true difference 0) by
simulation, 95% CI and ±0.05 margin, learnability between-seed SD, at the
decision's own bootstrap resample count (stats.N_BOOT) and 1,000 simulations
(as analysis/deepracer_power.py), with its Monte Carlo SE. Superiority power at
n is the normal approximation of the sizing rule.

    python analysis/testbed_power.py
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis import stats  # noqa: E402
from analysis.testbed_v8_verdicts import MARGIN, T3_FAMILY  # noqa: E402

FAMILY_SIZE = 5             # sized at 5: conservative relative to T3's actual family of 3
SEED_CAP = 20               # registered testbed seed count (spec §0.6 amendment, 2026-09-30)
SEED_FLOOR = 10
# Equivalence-power simulations; 1,000 as analysis/deepracer_power.py's EQ_SIMS.
# Each simulated test resamples stats.N_BOOT times (the decision's own count).
EQ_SIMS = 1_000
SEED_RULE = ('n = SEED_CAP = 20 (the registered cap), so both the 0.10 superiority and the ±0.05 '
             'equivalence predictions have power >= 0.80; the superiority-only rule gave n_superiority '
             'and ignored equivalence, and the 5-seed SD estimate makes tight sizing fragile.')


def _n_raw(sd, delta, alpha, family_size, power) -> int:
    z = statistics.NormalDist()
    z_a = z.inv_cdf(1 - alpha / family_size / 2)
    z_b = z.inv_cdf(power)
    return math.ceil(2 * ((z_a + z_b) * sd / delta) ** 2)


def seeds_for_power(sd: float, delta: float = 0.10, alpha: float = 0.05, family_size: int = FAMILY_SIZE,
                    power: float = 0.80, floor: int = SEED_FLOOR, cap: int = SEED_CAP) -> int:
    """The superiority-only sizing rule (superseded as the registered n; kept as provenance)."""
    return min(cap, max(floor, _n_raw(sd, delta, alpha, family_size, power)))


def superiority_power(sd: float, n: int, delta: float = 0.10, alpha: float = 0.05,
                      family_size: int = FAMILY_SIZE) -> float:
    """Two-sample normal-approximation power at n seeds per cell (the model of _n_raw)."""
    if sd <= 0:
        return 1.0
    z = statistics.NormalDist()
    z_a = z.inv_cdf(1 - alpha / family_size / 2)
    return z.cdf(delta / (sd * math.sqrt(2.0 / n)) - z_a)


def _eq_power(sd: float, n: int) -> tuple[float, float]:
    p = stats.equivalence_power(sd, n, MARGIN, sims=EQ_SIMS, n_boot=stats.N_BOOT,
                                ci=stats.CI, rng=np.random.default_rng(0))
    return p, math.sqrt(p * (1.0 - p) / EQ_SIMS)      # Monte Carlo SE of the simulated proportion


def main() -> None:
    gate = json.loads((REPO / 'results' / 'learnability_gate.json').read_text())
    if not gate.get('passed') or gate.get('budget') is None:
        raise SystemExit('learnability gate is BLOCKED (passed=false or budget=null); '
                         'no seed count to compute')
    if not gate.get('overrides_hash'):
        raise SystemExit('learnability_gate.json records no overrides_hash; re-run '
                         'deepracer/testbed/learnability_gate.py')
    sd = statistics.stdev(gate['per_seed'])
    # budget and overrides_hash tie this seed count to the gate run it came
    # from; sweep.v8_inputs() refuses a power file that does not match.
    n = SEED_CAP
    n_sup = seeds_for_power(sd)
    eq_p, eq_se = _eq_power(sd, n)
    eq_p_sup, eq_se_sup = _eq_power(sd, n_sup)
    out = dict(sd=sd, n_raw=_n_raw(sd, 0.10, 0.05, FAMILY_SIZE, 0.80), n_superiority=n_sup, n=n,
               seed_rule=SEED_RULE,
               delta=0.10, alpha=0.05, family_size=FAMILY_SIZE, power=0.80, source='results/learnability_gate.json',
               budget=gate['budget'], overrides_hash=gate['overrides_hash'],
               t3_family_size=len(T3_FAMILY),
               family_size_note=f'seeds sized at family {FAMILY_SIZE}, conservative relative to the actual '
                                f'T3 Holm family of {len(T3_FAMILY)}',
               superiority_power=superiority_power(sd, n),
               superiority_power_at_n_superiority=superiority_power(sd, n_sup),
               equivalence_power=eq_p, equivalence_power_mc_se=eq_se,
               equivalence_n=n, equivalence_margin=MARGIN, equivalence_ci=stats.CI, equivalence_sims=EQ_SIMS,
               equivalence_n_boot=stats.N_BOOT,
               equivalence_n_superiority=n_sup, equivalence_power_at_n_superiority=eq_p_sup,
               equivalence_power_at_n_superiority_mc_se=eq_se_sup,
               equivalence_note='P(declared equivalent | true difference 0): both 95% CI bounds inside '
                                '±equivalence_margin, at n seeds per cell, seed SD = sd; the n_superiority '
                                'figure shows why the superiority-only rule was amended')
    path = REPO / 'results' / 'testbed_power.json'
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, path)
    print(out)


if __name__ == '__main__':
    main()
