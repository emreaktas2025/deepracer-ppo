"""
Testbed seed count (Revision 8 spec §4.5, amended in §0.6).

Two-sample normal approximation for 80% power to detect a 0.10
normalised-distance difference at alpha = 0.05 / 5 (Holm's first step for
T3, the largest testbed family). The between-seed SD comes from the sighted
learnability runs. The result is floored at 10 and capped at 20.

The family size is 5 although T3's actual Holm family is 3
({ordered_k4, sighted_k1, gru_k1} vs k=1, analysis.testbed_v8_verdicts):
sizing at 5 is conservative relative to 3 (final-review ruling I3).

It also states the equivalence tests' power (ruling I1): P(declare
equivalent | true difference 0) by simulation at the registered n, 95% CI and
±0.05 margin, with the learnability between-seed SD.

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
EQ_SIMS = 400               # equivalence-power simulations
EQ_N_BOOT = 500             # bootstrap resamples per simulated equivalence test


def _n_raw(sd, delta, alpha, family_size, power) -> int:
    z = statistics.NormalDist()
    z_a = z.inv_cdf(1 - alpha / family_size / 2)
    z_b = z.inv_cdf(power)
    return math.ceil(2 * ((z_a + z_b) * sd / delta) ** 2)


def seeds_for_power(sd: float, delta: float = 0.10, alpha: float = 0.05, family_size: int = FAMILY_SIZE,
                    power: float = 0.80, floor: int = 10, cap: int = 20) -> int:
    return min(cap, max(floor, _n_raw(sd, delta, alpha, family_size, power)))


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
    n = seeds_for_power(sd)
    out = dict(sd=sd, n_raw=_n_raw(sd, 0.10, 0.05, FAMILY_SIZE, 0.80), n=n,
               delta=0.10, alpha=0.05, family_size=FAMILY_SIZE, power=0.80, source='results/learnability_gate.json',
               budget=gate['budget'], overrides_hash=gate['overrides_hash'],
               t3_family_size=len(T3_FAMILY),
               family_size_note=f'seeds sized at family {FAMILY_SIZE}, conservative relative to the actual '
                                f'T3 Holm family of {len(T3_FAMILY)}',
               equivalence_power=stats.equivalence_power(sd, n, MARGIN, sims=EQ_SIMS, n_boot=EQ_N_BOOT,
                                                         ci=stats.CI, rng=np.random.default_rng(0)),
               equivalence_n=n, equivalence_margin=MARGIN, equivalence_ci=stats.CI, equivalence_sims=EQ_SIMS,
               equivalence_n_boot=EQ_N_BOOT,
               equivalence_note='P(declared equivalent | true difference 0): both 95% CI bounds inside '
                                '±equivalence_margin, at n seeds per cell, seed SD = sd')
    path = REPO / 'results' / 'testbed_power.json'
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, path)
    print(out)


if __name__ == '__main__':
    main()
