"""
Sweep runner for the pre-registered T1-T5 testbed grid.

Source of truth for the grid is `docs/specs/2026-09-08-observability-plateau-
study-design.md` §5.1 -- each `grid_t*` function below is a direct transcription
of one row of that table, not a re-derivation from any summary of it. Read the
docstring on each grid function next to the spec row it encodes if the two
need to be checked against each other.

Design decisions made here that the spec does not spell out at field level,
recorded so they are auditable rather than silent:

- **Reward form for T3/T4/T5.** Only T1 (the reward x observability confound)
  and T2 ("v1 reward held") name a reward form explicitly. T3, T4 and T5 do
  not, so they use `TestbedConfig`'s own default (`reward='absolute'`, the v2
  form) rather than an inferred value -- the same default the testbed's own
  learning-gate test (`test_agent_learns_when_velocity_is_observable`) trains
  under.
- **`TestbedConfig.seed` is left at its default (0) everywhere; the swept
  seed axis is `train()`'s `seed` argument.** `TestbedConfig.seed` only seeds
  the mild post-corner curvature (`make_track`) and the env's own RNG at
  construction; the corner position and the pre-corner approach -- the part
  of the geometry every hypothesis in this study is actually about -- do not
  depend on it. Varying it per seed would let T4's corner-position comparison
  be confounded by unrelated post-corner track noise across seeds. `train()`'s
  `seed` argument (which seeds Python/NumPy/Torch and the env's `reset`) is
  the axis the existing `test_seeds_are_reproducible` test already treats as
  "the seed", so this follows that convention rather than inventing a second
  one.
- **T1/T2/T4/T5 hold `include_velocity=False`.** Only T3's "explicit
  velocity" arm turns it on; everywhere else, observability is manipulated
  through frame count (`num_frames`), matching each row's own "obs {k=...}"
  or "k=..." phrasing.

Every run's full config, seed and endpoint statistics are written to
`deepracer/sweeps/<sweep_dir>/<cell_id>__seed<seed>.json`, one file per
run, keyed by (sweep_dir, cell_id, seed) via the path. A run whose file
already exists -- and records the job's own config and budget; any other
file stops the sweep rather than being reused -- is skipped without being
retrained, which is what makes an
interrupted sweep resumable at the level of individual runs rather than
whole experiments. `sweep_dir` is normally just the experiment name, but can
be overridden with `--tag` -- used for the pre-registered T1 budget-
robustness check (spec §0 Revision 5): `--experiment T1 --budget 500000
--tag T1_budget500k` runs the same T1 grid at a different budget into its
own directory, so it cannot collide with or overwrite the production T1
results at 2,000,000 steps.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_TESTBED_ROOT = Path(__file__).resolve().parent.parent   # deepracer/
if str(_TESTBED_ROOT) not in sys.path:
    sys.path.insert(0, str(_TESTBED_ROOT))

from testbed.env import TestbedConfig  # noqa: E402
from testbed.gates import T5_INERTIAS  # noqa: E402  (the inertias the T5 predictions use)

BUDGET = 2_000_000                    # spec §0 Revision 5 -- measured, not asserted
ROBUSTNESS_BUDGET = 500_000           # spec §0 Revision 5 -- T1 budget-robustness check
DEFAULT_WORKERS = 8                   # 8 performance cores on the target machine
SWEEP_DIR = _TESTBED_ROOT / 'sweeps'
WINDOW_FRACTION = 0.1                 # final 10% of steps -- spec §6 primary endpoint window

SEEDS_10 = tuple(range(10))
SEEDS_5 = tuple(range(5))


def _cells(cell_id: str, overrides: dict, seeds: tuple[int, ...]) -> list[tuple[str, TestbedConfig, int]]:
    return [(cell_id, TestbedConfig(**overrides), seed) for seed in seeds]


def grid_t1() -> list[tuple[str, TestbedConfig, int]]:
    """
    Spec §5.1 T1: "reward {v1 ratio, v2 absolute} x obs {k=1, k=4}", 10 seeds,
    40 runs. The exact 2x2 that commit af4ee8b changed jointly -- the only
    dimensions that vary are `reward` and `num_frames`.
    """
    cells = []
    for reward in ('ratio', 'absolute'):
        for k in (1, 4):
            cells += _cells(
                f'{reward}_k{k}',
                dict(reward=reward, num_frames=k, include_velocity=False),
                SEEDS_10,
            )
    assert len(cells) == 40
    return cells


def grid_t2() -> list[tuple[str, TestbedConfig, int]]:
    """
    Spec §5.1 T2: "k in {1,2,3,4}, v1 reward held", 10 seeds, 40 runs. The
    only dimension that varies is `num_frames`; reward is held at 'ratio'
    (v1) across all four cells, per the row's explicit "held".
    """
    cells = []
    for k in (1, 2, 3, 4):
        cells += _cells(
            f'k{k}',
            dict(reward='ratio', num_frames=k, include_velocity=False),
            SEEDS_10,
        )
    assert len(cells) == 40
    return cells


def grid_t3() -> list[tuple[str, TestbedConfig, int]]:
    """
    Spec §5.1 T3: "k=1 + explicit velocity . k=4 shuffled . GRU at k=1", 10
    seeds, 30 runs. Three arms, each a single-dimension change from a common
    blind-k=1-MLP baseline (that baseline itself is not re-run here -- it is
    T2's k=1 cell):

      - explicit_velocity_k1: include_velocity=True only.
      - shuffled_k4:           num_frames=4, shuffle_frames=True only.
      - gru_k1:                policy='gru' only (num_frames stays 1).
    """
    cells = []
    cells += _cells('explicit_velocity_k1', dict(num_frames=1, include_velocity=True), SEEDS_10)
    cells += _cells('shuffled_k4', dict(num_frames=4, include_velocity=False, shuffle_frames=True), SEEDS_10)
    cells += _cells('gru_k1', dict(num_frames=1, include_velocity=False, policy='gru'), SEEDS_10)
    assert len(cells) == 30
    return cells


def grid_t4() -> list[tuple[str, TestbedConfig, int]]:
    """
    Spec §5.1 T4: "first_corner_at in {100, 150, 200}, k=1", 10 seeds, 30
    runs. The only dimension that varies is `first_corner_at`; `length`
    (400) and `max_episode_steps` (400, Revision 6) are left at their defaults for every
    cell, since the spec varies only the corner's position, not the track.
    """
    cells = []
    for corner in (100, 150, 200):
        cells += _cells(
            f'corner{corner}',
            dict(first_corner_at=corner, num_frames=1, include_velocity=False),
            SEEDS_10,
        )
    assert len(cells) == 30
    return cells


def grid_t5() -> list[tuple[str, TestbedConfig, int]]:
    """
    Spec §5.1 T5: "inertia in {0, 0.75, 0.96} x k in {1,4}", 5 seeds, 30 runs.
    The only dimensions that vary are `inertia` and `num_frames`.
    """
    cells = []
    for inertia in (0.0, 0.75, 0.96):
        for k in (1, 4):
            cells += _cells(
                f'inertia{inertia}_k{k}',
                dict(inertia=inertia, num_frames=k, include_velocity=False),
                SEEDS_5,
            )
    assert len(cells) == 30
    return cells


GRIDS = {'T1': grid_t1, 'T2': grid_t2, 'T3': grid_t3, 'T4': grid_t4, 'T5': grid_t5}


# ---------------------------------------------------------------------------
# Revision 8 (spec §4.4). The configuration, budget and seed count come from
# the committed gate outputs, never from constants here. The grid refuses to
# run (only --dry-run works) until the prereg-v8 tag exists and HEAD
# descends from it.
RESULTS_DIR = _TESTBED_ROOT.parent / 'results'


FROZEN_INPUTS = ('ceiling_gate_adopted.json', 'learnability_gate.json', 'testbed_power.json')


def _load_input(name: str) -> dict:
    path = RESULTS_DIR / name
    if not path.exists():
        raise SystemExit(f'Revision 8 grid refused: {path} is missing (no adopted testbed; '
                         f'spec §4.2-4.5 gates must pass first).')
    return json.loads(path.read_text())


def check_gate_inputs(adopted: dict, learn: dict, power: dict) -> None:
    """Cross-provenance of the three gate outputs, as loaded dicts: the
    adopted gate has overrides, the learnability gate passed (not BLOCKED) on
    exactly those overrides, and the power file was computed from that
    gate's budget and overrides. The adopted file must also record the
    nested-observation dominance rule (spec §0.6) the ceiling search applies
    -- a file without it predates the rule and adopted on raw ceilings -- and
    the learnability gate must have used that file's dominated sighted
    ceiling. Raises SystemExit naming the file on any mismatch; returns None
    when consistent. Importable so that protocol/build_protocol.py can apply
    the same checks without copying."""
    from src.run_record import config_hash
    from testbed.gates import CEILING_RULE
    overrides = adopted.get('overrides')
    if not isinstance(overrides, dict):
        raise SystemExit('Revision 8 grid refused: ceiling_gate_adopted.json records no overrides.')
    if adopted.get('ceiling_rule') != CEILING_RULE:
        raise SystemExit('Revision 8 grid refused: ceiling_gate_adopted.json records ceiling_rule '
                         f"{adopted.get('ceiling_rule')!r}, not {CEILING_RULE!r} (a verdict from "
                         'before the dominance rule); re-run the ceiling search.')
    sighted = (adopted.get('ceilings') or {}).get('sighted_k1')
    if not learn.get('passed') or learn.get('budget') is None:
        raise SystemExit('Revision 8 grid refused: learnability_gate.json is BLOCKED '
                         f"(passed={learn.get('passed')!r}, budget={learn.get('budget')!r}).")
    if learn.get('overrides') != overrides:
        raise SystemExit('Revision 8 grid refused: learnability_gate.json overrides '
                         f"{learn.get('overrides')!r} do not equal the adopted overrides {overrides!r} "
                         '(ceiling_gate_adopted.json); re-run the learnability gate.')
    if sighted is None or learn.get('ceiling') != sighted:
        raise SystemExit(f"Revision 8 grid refused: learnability_gate.json ceiling {learn.get('ceiling')!r} "
                         f'does not equal the adopted dominated sighted_k1 ceiling {sighted!r} '
                         '(ceiling_gate_adopted.json); re-run the learnability gate.')
    if power.get('budget') != learn['budget']:
        raise SystemExit(f"Revision 8 grid refused: testbed_power.json budget {power.get('budget')!r} "
                         f"does not equal the learnability budget {learn['budget']!r}; re-run "
                         'analysis/testbed_power.py.')
    if power.get('overrides_hash') != config_hash(overrides):
        raise SystemExit(f"Revision 8 grid refused: testbed_power.json overrides_hash "
                         f"{power.get('overrides_hash')!r} does not equal the adopted overrides' "
                         f'{config_hash(overrides)!r}; re-run analysis/testbed_power.py.')


def v8_inputs() -> tuple[dict, int, tuple[int, ...]]:
    """The adopted overrides, the production budget and the seeds, read from
    the three gate outputs and cross-checked by `check_gate_inputs`."""
    adopted = _load_input('ceiling_gate_adopted.json')
    learn = _load_input('learnability_gate.json')
    power = _load_input('testbed_power.json')
    check_gate_inputs(adopted, learn, power)
    return adopted['overrides'], int(learn['budget']), tuple(range(int(power['n'])))


def _v8_cells(cell_id: str, extra: dict) -> list[tuple[str, TestbedConfig, int]]:
    from testbed.gates import v8_config
    overrides, _, seeds = v8_inputs()
    return [(cell_id, v8_config(**overrides, **extra), s) for s in seeds]


# Single source of truth for the Revision 8 testbed grid's cell ids and their
# defining overrides (spec §5.1's v8 amendment), keyed by experiment then
# cell id, in the order each experiment's cells are meant to run. Every
# `grid_v8_*` function below builds from this, and `protocol/build_protocol.py`
# reads it directly (without calling the grid functions) to hash each cell's
# defining config for the frozen pre-registration record.
V8_CELL_EXTRAS: dict[str, dict[str, dict]] = {
    'T2v8': {f'k{k}': dict(num_frames=k) for k in (1, 2, 3, 4)},
    'T3v8': {
        'sighted_k1': dict(num_frames=1, include_velocity=True),
        'gru_k1': dict(num_frames=1, policy='gru'),
        'ordered_k4': dict(num_frames=4),
        'repeated_k4': dict(num_frames=4, stack_mode='repeated'),
        'shuffled_k4': dict(num_frames=4, stack_mode='shuffled'),
    },
    'T4v8': {f'severe{fs}': dict(num_frames=1, first_severe_corner_at=fs) for fs in (100, 150, 200)},
    'T5v8': {f'inertia{i}_k{k}': dict(inertia=i, num_frames=k)
             for i in T5_INERTIAS for k in (1, 4)},
}


def _grid_from_cell_extras(experiment: str) -> list[tuple[str, TestbedConfig, int]]:
    return [c for cell_id, extra in V8_CELL_EXTRAS[experiment].items() for c in _v8_cells(cell_id, extra)]


def grid_v8_t2():
    return _grid_from_cell_extras('T2v8')


def grid_v8_t3():
    return _grid_from_cell_extras('T3v8')


def grid_v8_t4():
    return _grid_from_cell_extras('T4v8')


def grid_v8_t5():
    return _grid_from_cell_extras('T5v8')


GRIDS_V8 = {'T2v8': grid_v8_t2, 'T3v8': grid_v8_t3, 'T4v8': grid_v8_t4, 'T5v8': grid_v8_t5}


def assert_preregistered() -> None:
    tag = subprocess.run(['git', 'tag', '--list', 'prereg-v8'], capture_output=True, text=True,
                         cwd=_TESTBED_ROOT.parent)
    if 'prereg-v8' not in tag.stdout.split():
        raise SystemExit('Revision 8 grid refused: tag prereg-v8 does not exist (spec §3: freeze first).')
    anc = subprocess.run(['git', 'merge-base', '--is-ancestor', 'prereg-v8', 'HEAD'],
                         capture_output=True, text=True, cwd=_TESTBED_ROOT.parent)
    if anc.returncode != 0:
        raise SystemExit('Revision 8 grid refused: HEAD does not descend from prereg-v8.')
    # The gate outputs that fix the configuration, budget and seeds must be
    # exactly the frozen ones: byte-identical to prereg-v8's and unmodified.
    for name in FROZEN_INPUTS:
        rel = f'results/{name}'
        tagged = subprocess.run(['git', 'show', f'prereg-v8:{rel}'], capture_output=True,
                                cwd=_TESTBED_ROOT.parent)
        current = RESULTS_DIR / name
        if tagged.returncode != 0 or not current.exists() or tagged.stdout != current.read_bytes():
            raise SystemExit(f'Revision 8 grid refused: {rel} differs from (or is missing at) '
                             'its prereg-v8 version.')
        status = subprocess.run(['git', 'status', '--porcelain', '--', rel], capture_output=True,
                                text=True, cwd=_TESTBED_ROOT.parent)
        if status.stdout.strip():
            raise SystemExit(f'Revision 8 grid refused: {rel} is modified in the working tree '
                             f'({status.stdout.strip()!r}).')


def result_path(sweep_dir: str, cell_id: str, seed: int) -> Path:
    return SWEEP_DIR / sweep_dir / f'{cell_id}__seed{seed}.json'


def cached_run_ok(job: tuple[str, str, str, dict, int, int]) -> bool:
    """True if the job's result file exists and records the job's own config
    and budget; False if absent. A file recording anything else is never
    silently reused or overwritten: SystemExit naming it."""
    sweep_dir, _, cell_id, cfg_dict, seed, budget = job
    path = result_path(sweep_dir, cell_id, seed)
    if not path.exists():
        return False
    rec = json.loads(path.read_text())
    if rec.get('config') != json.loads(json.dumps(cfg_dict)) or rec.get('budget') != budget:
        raise SystemExit(f"Cached run file '{path}' records a different config or budget "
                         f"(budget {rec.get('budget')!r} vs {budget!r}) than this job; refusing to "
                         'reuse or overwrite it.')
    return True


def _run_one(job: tuple[str, str, str, dict, int, int]) -> tuple[str, str]:
    """
    Worker entry point. Runs exactly one (experiment, cell_id, seed) and
    writes its result file under `sweep_dir` (normally == experiment; see
    `--tag`). Executed in a separate process, so all imports it needs are
    re-done here rather than assumed from the parent's state.
    """
    sweep_dir, experiment, cell_id, cfg_dict, seed, budget = job
    path = result_path(sweep_dir, cell_id, seed)
    if cached_run_ok(job):
        return str(path), 'skipped'

    import torch
    # Multi-threaded BLAS makes reduction order nondeterministic across
    # processes, which would break run-to-run reproducibility -- every
    # worker must do this before any tensor op.
    torch.set_num_threads(1)

    from testbed.env import TestbedConfig as _TestbedConfig
    from testbed.train import (
        crash_rate, final_window_indices, finish_rate, mean_crash_position, train,
    )

    cfg = _TestbedConfig(**cfg_dict)
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=budget, seed=seed)
    wall_clock_seconds = time.time() - t0

    idx = final_window_indices(result, fraction=WINDOW_FRACTION, total_timesteps=budget)
    finished_w = [result.episode_finished[i] for i in idx]
    lengths_w = [result.episode_lengths[i] for i in idx]
    terminated_w = [result.episode_terminated[i] for i in idx]
    positions_w = [result.episode_end_positions[i] for i in idx]

    record = {
        'experiment': experiment,
        'sweep_dir': sweep_dir,
        'cell_id': cell_id,
        'seed': seed,
        'config': cfg_dict,
        'budget': budget,
        'window_fraction': WINDOW_FRACTION,
        'finish_rate': finish_rate(finished_w),
        'mean_length_final_window': (
            float(sum(lengths_w) / len(lengths_w)) if lengths_w else 0.0
        ),
        'crash_rate_final_window': crash_rate(terminated_w),
        'mean_crash_position_final_window': mean_crash_position(positions_w, terminated_w),
        'total_episodes': len(result.episode_lengths),
        'global_steps': result.global_steps,
        'wall_clock_seconds': wall_clock_seconds,
    }
    if cfg.random_track:
        from testbed.endpoint import final_window_normalized_distance
        record['normalized_distance'] = final_window_normalized_distance(result, cfg, budget, WINDOW_FRACTION)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix('.json.tmp')
    tmp_path.write_text(json.dumps(record, indent=2))
    tmp_path.rename(path)   # write-then-rename: a killed worker never leaves a partial result file
    return str(path), 'done'


def build_jobs(
    experiments: list[str], budget: int, tag: str | None = None,
) -> list[tuple[str, str, str, dict, int, int]]:
    jobs = []
    for experiment in experiments:
        sweep_dir = tag if tag is not None else experiment
        grids = GRIDS_V8 if experiment in GRIDS_V8 else GRIDS
        for cell_id, cfg, seed in grids[experiment]():
            jobs.append((sweep_dir, experiment, cell_id, dataclasses.asdict(cfg), seed, budget))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--experiment', choices=list(GRIDS) + list(GRIDS_V8) + ['all'], default='all',
        help="Which experiment to run (default: all -- the legacy T1-T5 set).",
    )
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        '--budget', type=int, default=None,
        help=(
            'Total training timesteps per run. Default: BUDGET (2,000,000) for '
            "legacy (T1-T5) experiments; the learnability-gate budget "
            '(results/learnability_gate.json) for Revision 8 (v8) experiments, '
            'where passing --budget is refused.'
        ),
    )
    parser.add_argument(
        '--tag', type=str, default=None,
        help=(
            'Write results under deepracer/sweeps/<tag>/ instead of '
            '<experiment>/ -- for the T1 budget-robustness check '
            '(--experiment T1 --budget 500000 --tag T1_budget500k), so it '
            "cannot collide with T1's production results. Only valid with a "
            "single --experiment (not 'all')."
        ),
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print cell/run counts per experiment and exit without training.',
    )
    args = parser.parse_args()

    if args.tag is not None and args.experiment == 'all':
        parser.error('--tag requires a single --experiment, not "all".')

    experiments = list(GRIDS) if args.experiment == 'all' else [args.experiment]
    is_v8 = any(experiment in GRIDS_V8 for experiment in experiments)
    if is_v8 and args.budget is not None:
        raise SystemExit('--budget is refused for Revision 8 experiments; the budget is frozen '
                         'in results/learnability_gate.json (spec §4.3).')

    if args.dry_run:
        total = 0
        for experiment in experiments:
            grids = GRIDS_V8 if experiment in GRIDS_V8 else GRIDS
            cells = grids[experiment]()
            n_cells = len({c[0] for c in cells})
            n_runs = len(cells)
            total += n_runs
            print(f'{experiment}: {n_cells} cells, {n_runs} runs')
        print(f'TOTAL: {total} runs')
        return

    if is_v8:
        assert_preregistered()
        budget = v8_inputs()[1]
    else:
        budget = args.budget if args.budget is not None else BUDGET

    jobs = build_jobs(experiments, budget, tag=args.tag)
    pending = [job for job in jobs if not cached_run_ok(job)]
    skipped = len(jobs) - len(pending)
    print(f'{len(jobs)} runs requested, {skipped} already done, {len(pending)} to run '
          f'with {args.workers} workers.')

    if not pending:
        print('Nothing to do.')
        return

    t_start = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, job): job for job in pending}
        for future in as_completed(futures):
            sweep_dir, experiment, cell_id, _, seed, _ = futures[future]
            path, status = future.result()
            done += 1
            elapsed = time.time() - t_start
            print(f'[{done}/{len(pending)}] {sweep_dir}/{cell_id} seed={seed} '
                  f'-> {status} ({elapsed:.0f}s elapsed)')

    print(f'Sweep chunk complete: {len(pending)} runs in {time.time() - t_start:.0f}s.')


if __name__ == '__main__':
    main()
