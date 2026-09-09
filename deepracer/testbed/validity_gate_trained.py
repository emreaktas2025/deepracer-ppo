"""
Instrument-validity gate, part 2 (spec §0 Revision 7): a TRAINED agent, not
just the hand-written reference policy.

**History, because the requirement here has already been wrong once.**
Revision 6 required a trained blind policy to crash at a materially
non-zero rate (>= 0.10) at the tightened 400-step cap. It measured 0.000
crash rate AND 0.000 finish rate across 5 seeds and read that as a fourth
instrument failure -- a blind policy evading the pathology by dawdling.
That diagnosis was wrong. Computed directly under the `absolute` reward at
this config: fast-and-braking returns 170.8 (finishes in 367 steps),
always-slowest returns 89.0 (reaches the cap, never finishes), flat-out
returns 11.3 (crashes). A blind agent can see the corner in its rays but
cannot brake in time from full speed -- braking needs ~9.6 cells against an
8-cell horizon -- so its real choices are crash for 11.3 or cruise for 89.0.
**Cruising is correct play**, not evasion: no competent blind policy will
ever crash at a materially non-zero rate here, so requiring one to was
demanding incompetence. Blind finish rate 0.00 against a sighted policy
that needs 367 of 400 available steps is the sharpest separation this
instrument has produced -- failing to finish, not crashing, is the
pathology a velocity-blind agent actually exhibits in this environment. See
spec §0 Revision 7 for the full retraction.

**The corrected gate** discriminates the control contrast directly instead
of gating on crash rate:

1. A **blind** policy (`include_velocity=False`, k=1) trained to convergence
   at the production budget (2,000,000 steps) must **fail**: mean finish
   rate over the final 10% of steps, across 5 seeds, **<= 0.15**.
2. A **sighted** policy (`include_velocity=True`, k=1), identical config,
   budget and seeds, must **succeed**: mean finish rate over the same
   window **>= 0.70**.
3. The hand-written reference-policy check (§5.0,
   tests/test_testbed_reference_policies.py) is retained as a cheap
   necessary-but-insufficient precondition.

`crash_rate_final_window` is still recorded per seed for both conditions --
it is diagnostic information, not a gating criterion.

If either threshold is not met, STOP and report BLOCKED with the numbers.
Per spec §0 Revision 7: a failure here that leaves *neither* condition able
to finish is a real dynamic-range problem, not evidence the thresholds are
wrong -- do not go searching for a configuration that clears them.

Run as: python deepracer/testbed/validity_gate_trained.py
Resumable: each (condition, seed) result is cached under
deepracer/sweeps/validity_gate_trained/<condition>_seed<N>.json and
skipped if present -- the blind results from the Revision 6 run are reused
as-is (same config, same budget, same cap; only the pass/fail requirement
changed), not retrained.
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
WINDOW_FRACTION = 0.1
OUT_DIR = _TESTBED_ROOT / 'sweeps' / 'validity_gate_trained'

CONDITIONS = {
    'blind': dict(num_frames=1, include_velocity=False),
    'sighted': dict(num_frames=1, include_velocity=True),
}
THRESHOLDS = {
    'blind': ('<=', 0.15),
    'sighted': ('>=', 0.70),
}


def _run_one(job: tuple[str, int]) -> dict:
    condition, seed = job
    out_path = OUT_DIR / f'{condition}_seed{seed}.json'
    if out_path.exists():
        return json.loads(out_path.read_text())

    import torch
    torch.set_num_threads(1)
    from testbed.env import TestbedConfig
    from testbed.train import crash_rate, final_window_indices, finish_rate, train

    cfg = TestbedConfig(**CONDITIONS[condition])
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=BUDGET, seed=seed)
    wall_clock_seconds = time.time() - t0

    idx = final_window_indices(result, fraction=WINDOW_FRACTION, total_timesteps=BUDGET)
    terminated_w = [result.episode_terminated[i] for i in idx]
    finished_w = [result.episode_finished[i] for i in idx]

    record = {
        'condition': condition,
        'seed': seed,
        'crash_rate_final_window': crash_rate(terminated_w),   # diagnostic only, not gated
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
    jobs = [(cond, seed) for cond in CONDITIONS for seed in SEEDS]
    pending = [j for j in jobs if not (OUT_DIR / f'{j[0]}_seed{j[1]}.json').exists()]
    print(f'{len(jobs)} (condition, seed) runs, {len(jobs) - len(pending)} already done, '
          f'{len(pending)} to run.')
    if pending:
        with ProcessPoolExecutor(max_workers=min(8, len(pending))) as pool:
            futures = {pool.submit(_run_one, job): job for job in pending}
            for future in as_completed(futures):
                rec = future.result()
                print(f"{rec['condition']} seed {rec['seed']}: "
                      f"finish_rate={rec['finish_rate_final_window']:.3f} "
                      f"crash_rate={rec['crash_rate_final_window']:.3f} (diagnostic only) "
                      f"(n={rec['n_episodes_final_window']} episodes, "
                      f"{rec['wall_clock_seconds']:.0f}s)")

    all_pass = True
    print()
    for condition, cfg_overrides in CONDITIONS.items():
        records = {s: json.loads((OUT_DIR / f'{condition}_seed{s}.json').read_text()) for s in SEEDS}
        finish_rates = [records[s]['finish_rate_final_window'] for s in SEEDS]
        crash_rates = [records[s]['crash_rate_final_window'] for s in SEEDS]
        mean_finish = sum(finish_rates) / len(finish_rates)
        mean_crash = sum(crash_rates) / len(crash_rates)
        op, threshold = THRESHOLDS[condition]
        passed = (mean_finish <= threshold) if op == '<=' else (mean_finish >= threshold)
        all_pass = all_pass and passed

        print(f'{condition.upper()} (include_velocity={cfg_overrides["include_velocity"]}):')
        print(f'  per-seed finish_rate: '
              + ', '.join(f'{s}:{records[s]["finish_rate_final_window"]:.3f}' for s in SEEDS))
        print(f'  per-seed crash_rate (diagnostic only, not gated): '
              + ', '.join(f'{s}:{records[s]["crash_rate_final_window"]:.3f}' for s in SEEDS))
        print(f'  mean finish_rate = {mean_finish:.3f}  (must be {op} {threshold})  '
              f'-> {"PASS" if passed else "FAIL"}')
        print(f'  mean crash_rate = {mean_crash:.3f}  (reported, not gated)')
        print()

    if all_pass:
        print('GATE PASSES: the instrument discriminates the control contrast -- blind fails '
              'to finish, sighted finishes reliably.')
        return 0
    print('GATE FAILS. Per spec §0 Revision 7: STOP -- this is a real dynamic-range problem, '
          'not evidence the thresholds are wrong. Do not go searching for a configuration '
          'that clears them.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
