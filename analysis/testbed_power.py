"""
Testbed seed count (Revision 8 spec §4.5, amended in §0.6).

Two-sample normal approximation for 80% power to detect a 0.10
normalised-distance difference at alpha = 0.05 / 5 (Holm's first step for
T3, the largest testbed family). The between-seed SD comes from the sighted
learnability runs. The result is floored at 10 and capped at 20.

    python analysis/testbed_power.py
"""
from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _n_raw(sd, delta, alpha, family_size, power) -> int:
    z = statistics.NormalDist()
    z_a = z.inv_cdf(1 - alpha / family_size / 2)
    z_b = z.inv_cdf(power)
    return math.ceil(2 * ((z_a + z_b) * sd / delta) ** 2)


def seeds_for_power(sd: float, delta: float = 0.10, alpha: float = 0.05, family_size: int = 5,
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
    out = dict(sd=sd, n_raw=_n_raw(sd, 0.10, 0.05, 5, 0.80), n=seeds_for_power(sd),
               delta=0.10, alpha=0.05, family_size=5, power=0.80, source='results/learnability_gate.json',
               budget=gate['budget'], overrides_hash=gate['overrides_hash'])
    path = REPO / 'results' / 'testbed_power.json'
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, path)
    print(out)


if __name__ == '__main__':
    main()
