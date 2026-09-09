"""
Instrument-validity gate, part 2 (spec §0 Revision 6): a TRAINED agent, not
just the hand-written reference policy.

F4: a hand-written flat-out policy crashes 20/20
(tests/test_testbed_reference_policies.py, §5.0's existing gate), but PPO
discovered a degenerate escape the hand-written policy cannot express --
dawdle just below the corner's limit speed -- and crashed on 0.00-0.01 of
episodes across all 170 cells of the Revision 5 grid, at a 500-step cap. A
gate that only exercises a hand-written policy cannot detect a strategy
that only *learning* finds.

This script trains a blind (k=1, no explicit velocity, all other config at
TestbedConfig defaults -- the same config T1's `absolute_k1` cell and T4/T5's
blind arms use) agent to convergence at the production budget (2,000,000
steps) across several seeds, and checks whether it still crashes at a
MATERIALLY NON-ZERO rate over the final 10% of training steps -- the same
window the study's primary endpoint uses, since what matters is the
*converged* policy's behavior, not an early-training transient.

**Threshold: mean crash_rate across seeds >= 0.10 (10%).** Justification:
  - It is roughly an order of magnitude above the 0.00-0.01 noise floor
    Revision 5's grid actually measured under the too-generous cap, so it
    cleanly distinguishes "the pathology is restored" from "still absent".
  - It does not require the agent to be incompetent: a materially non-zero
    but well-below-majority crash rate is consistent with a policy that has
    learned SOME risk mitigation while still being unable to eliminate the
    risk entirely -- which is the property T1/T2/T3/T5's null results need
    to be interpretable, and the property T4 needs (enough late-window
    crash events per seed to fit its regression -- 0-1 crashes per seed, as
    measured in the Revision 5 grid, was not enough).
  - It is far below the >50% majority the *hand-written*, deliberately
    incompetent reference policy is held to (§5.0) -- a converged, competent
    learner is not expected to fail more often than it succeeds.

Per spec §0 Revision 6: if this gate fails, STOP and report BLOCKED with the
numbers. Do not tighten the cap further, move the corner, raise inertia, or
otherwise search for a configuration that produces crashes -- three of this
project's own parameter choices have already failed that way (Revisions 1, 3
and this one), and a fourth chosen by search rather than derivation would be
worthless as a pre-registered instrument.

Run as: python deepracer/testbed/validity_gate_trained.py
Resumable: each seed's result is cached under
deepracer/sweeps/validity_gate_trained/seed<N>.json and skipped if present.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_TESTBED_ROOT = Path(__file__).resolve().parent.parent   # deepracer/
if str(_TESTBED_ROOT) not in sys.path:
    sys.path.insert(0, str(_TESTBED_ROOT))

BUDGET = 2_000_000
SEEDS = tuple(range(5))
THRESHOLD = 0.10
WINDOW_FRACTION = 0.1
OUT_DIR = _TESTBED_ROOT / 'sweeps' / 'validity_gate_trained'


def _run_one(seed: int) -> dict:
    out_path = OUT_DIR / f'seed{seed}.json'
    if out_path.exists():
        return json.loads(out_path.read_text())

    import torch
    torch.set_num_threads(1)
    from testbed.env import TestbedConfig
    from testbed.train import crash_rate, final_window_indices, finish_rate, train

    cfg = TestbedConfig(num_frames=1, include_velocity=False)   # blind, k=1, all other defaults
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=BUDGET, seed=seed)
    wall_clock_seconds = time.time() - t0

    idx = final_window_indices(result, fraction=WINDOW_FRACTION, total_timesteps=BUDGET)
    terminated_w = [result.episode_terminated[i] for i in idx]
    finished_w = [result.episode_finished[i] for i in idx]

    record = {
        'seed': seed,
        'crash_rate_final_window': crash_rate(terminated_w),
        'finish_rate_final_window': finish_rate(finished_w),
        'n_episodes_final_window': len(idx),
        'total_episodes': len(result.episode_lengths),
        'global_steps': result.global_steps,
        'wall_clock_seconds': wall_clock_seconds,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix('.json.tmp')
    tmp_path.write_text(json.dumps(record, indent=2))
    tmp_path.rename(out_path)
    return record


def main() -> int:
    print(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pending = [s for s in SEEDS if not (OUT_DIR / f'seed{s}.json').exists()]
    print(f'{len(SEEDS)} seeds, {len(SEEDS) - len(pending)} already done, {len(pending)} to run.')
    if pending:
        with ProcessPoolExecutor(max_workers=min(8, len(pending))) as pool:
            futures = {pool.submit(_run_one, s): s for s in pending}
            for future in as_completed(futures):
                rec = future.result()
                print(f"seed {rec['seed']}: crash_rate={rec['crash_rate_final_window']:.3f} "
                      f"finish_rate={rec['finish_rate_final_window']:.3f} "
                      f"(n={rec['n_episodes_final_window']} episodes in final window, "
                      f"{rec['wall_clock_seconds']:.0f}s)")

    records = {s: json.loads((OUT_DIR / f'seed{s}.json').read_text()) for s in SEEDS}
    crash_rates = [records[s]['crash_rate_final_window'] for s in SEEDS]
    mean_crash = sum(crash_rates) / len(crash_rates)

    print(f"\nPer-seed crash rate (final 10% of {BUDGET:,} steps): "
          + ', '.join(f'{s}:{records[s]["crash_rate_final_window"]:.3f}' for s in SEEDS))
    print(f"Mean crash rate across {len(SEEDS)} seeds: {mean_crash:.3f}  (threshold >= {THRESHOLD})")

    if mean_crash >= THRESHOLD:
        print(f"\nGATE PASSES: trained blind policy crashes at a materially non-zero rate "
              f"({mean_crash:.3f} >= {THRESHOLD}).")
        return 0
    print(f"\nGATE FAILS: trained blind policy crash rate ({mean_crash:.3f}) is below the "
          f"pre-declared threshold ({THRESHOLD}). Per spec §0 Revision 6: STOP -- do not tighten "
          f"the cap further, move the corner, raise inertia, or otherwise search for a "
          f"configuration that produces crashes.")
    return 1


if __name__ == '__main__':
    sys.exit(main())
