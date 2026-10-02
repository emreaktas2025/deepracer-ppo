# Exploratory dones-mechanism follow-up: implementation report

**Status: EXPLORATORY (post-hoc).** This implements the plan in `docs/exploratory/2026-10-02-dones-mechanism.md`, which was committed before any new data existed. E1 and E2 have been run. E3 is implemented and smoke-tested, but its 40 runs have not been made; the controller runs that compute. No confirmatory result, protocol file, frozen input or confirmatory code path was changed. The only change to existing code is the off-by-default `archived_dones_bug` argument.

## Commits (branch `rev8-study`, not pushed)

| commit | content |
|---|---|
| `dfc4e25` | `testbed(train)`: the off-by-default `archived_dones_bug` flag, with a pre-flag golden and its tests |
| `9291ca4` | `analysis(exploratory)`: `analysis/exploratory_dones.py` (e1, e2, e3-run, e3-analyse) and its tests |
| `a832788` | `results(exploratory)`: the E1 and E2 outputs in `results/exploratory/dones/` |

This report is not committed.

## 1. The testbed flag (`deepracer/testbed/train.py`)

`train(cfg, total_timesteps, seed, ..., archived_dones_bug: bool = False)`. It is a `train()` argument, not a `TestbedConfig` field, so no config hash changes. `protocol/build_protocol.py --check` still reports "protocol.yaml matches its inputs".

**What the archived trainer did** (`src/run.py`, around lines 345-393). After each env step it set `next_done = float(terminated or truncated)`. Then, if the episode had ended, it called `env.reset()`, and immediately after the reset it overwrote that value with `next_done = done_after_reset(fix_dones)`. For cells C/A/B/D/E/P this was 0.0.

The step's own reward was never modified, and there was no time-out bootstrap. `compute_gae` was then called with `last_done=next_done`. So for every kind of episode end (terminated or truncated), the dones buffer at the next episode's first step held 0. The end of a rollout behaved the same way: if an episode ended exactly on the last step, `last_done` was 0. The effect is that every terminal transition got `delta_T = r_T + gamma*V(s_0') - V(s_T)`, and GAE carried the next episode's advantages back into it.

**What the flag does (MLP path)** with `archived_dones_bug=True`:
- **Dones.** After the reset, `next_done = done_after_reset(fix_dones=False)` when the step ended an episode, and 0.0 otherwise. This calls the archived function itself, so the dones buffer and `last_done` are 0 everywhere, exactly as in the archived trainer.
- **Time-out bootstrap.** `rew_buf[step]` is the raw reward, and `timeout_bootstrap` is skipped. The next subsection explains why.
- **GRU path.** It is untouched. `train` raises `ValueError` if the flag is combined with `policy='gru'`. E3 does not need GRU, and in the GRU trainer the done buffer also segments the hidden state, so the bug there would mean something else.

**Truncated (time-out) steps versus terminated steps when the flag is on.** In the testbed (`cap_mode='timeout'` in the adopted configuration):

| episode end | fixed (flag off, current trainer) | flag on (archived semantics) |
|---|---|---|
| crash (`terminated`, reward 0) | target `r_T`; no bootstrap | `r_T + gamma*V(s_0')`, plus chained next-episode advantages |
| time-out (`capped`, not crashed) | `r_T + gamma*V(s_final)` in the reward; step marked done | `r_T + gamma*V(s_0')`, plus chained next-episode advantages; no `V(s_final)` term |
| finish (end of track) | target `r_T`; no bootstrap | `r_T + gamma*V(s_0')`, plus chained next-episode advantages |

The alternative was to keep `timeout_bootstrap` and only flip `next_done`. A time-out would then get `r_T + gamma*V(s_final) + gamma*V(s_0')`, bootstrapping twice. Neither trainer ever did that, and it would make capped episodes look much better than any real target.

Skipping the time-out bootstrap reproduces the archived rule: every episode end bootstraps from the next episode's first value, whatever the reason the episode ended. The archived trainer had no time-out handling at all. Even its fixed cell F treated truncation as terminal.

This leaves one difference the testbed cannot remove. The testbed's fixed arm bootstraps time-outs correctly with `V(s_final)`, while DeepRacer's F treated them as terminal. So at time-out steps, bug versus fixed in the testbed is `V(s_0')` versus `V(s_final)`, not `V(s_0')` versus 0. In DeepRacer this barely mattered, because only 4 of about 555K episodes truncated. In the testbed the final-window crash rate at k=1 is about 0.93 (T2v8 k1 seed 0), so roughly 7% of final-window episodes are time-outs.

**Tests** (`tests/test_testbed_dones_flag.py`, with `tests/fixtures/make_testbed_dones_flag_golden.py` and its `.npz`):
- **Pre-flag golden.** It was generated from the trainer before the flag existed. It captures every `compute_gae` input and output (rewards, values, dones, last value, last done, advantages) for every update, plus every per-episode record. There are two configurations: one where every episode is a time-out, with a reset landing on the rollout edge, and one with both crashes and time-outs. The default trainer reproduces it bit for bit.
- **Default versus explicit `False`.** The two are bit-identical.
- **Post-reset dones.** The flag changes the dones buffer exactly at the post-reset indices of the first rollout, which is the same trajectory in both runs. With the flag on, the dones buffer and `last_done` are zero for the whole run.
- **Time-out bootstrap.** With the flag on, rewards differ from the flag-off run exactly at the time-out steps (39, 79, 119), and `timeout_bootstrap` is never called.
- **GRU.** Combining the flag with `policy='gru'` is rejected.

## 2. `analysis/exploratory_dones.py`

```
python -m analysis.exploratory_dones e1          [--root DIR] [--out DIR]
python -m analysis.exploratory_dones e2          [--out DIR]
python -m analysis.exploratory_dones e3-run      [--workers N] [--out DIR] [--budget B] [--limit N]
python -m analysis.exploratory_dones e3-analyse  [--root DIR] [--out DIR]
```

**Labelling.** Every CSV starts with a `# EXPLORATORY (post-hoc): ...` comment line, so read it with `comment='#'`. Every TeX file has a leading comment, and its caption begins with "EXPLORATORY (post-hoc)". Every figure title and footnote, and `e2_condition.txt`, carries the same label.

**Determinism.** Re-running e1 and e2 gives byte-identical files, PNGs and PDFs included. Each bootstrap interval uses a fresh `np.random.default_rng(0)`.

## 3. E1: DeepRacer descriptives (run)

Outputs in `results/exploratory/dones/`: `e1_bins.csv` (cell × seed × 30K bin), `e1_escape.csv`, `e1_cells.{csv,tex}` and `e1_descriptives.{pdf,png}`.

**Definitions.**
- Episodes are binned by the step at which they ended, using complete 30K bins over 700K steps, as in `analysis.deepracer_verdicts`.
- "Off-track" is `is_offtrack`.
- "Lap or truncation" means not off-track, and either progress ≥ 100 or truncated.
- "Other" is the remainder: 10 terminated, not-off-track episodes with progress below 100.
- Time to escape is the end step of the first bin whose mean episode length exceeds 50.

Per-seed values are averaged over seeds:

| cell | dones | off-track % (whole run) | off-track %, final bin | mean lap progress % | seeds with a bin > 50 | time to escape per seed (seed order) |
|---|---|---|---|---|---|---|
| C | bug | 99.99 | 100.0 | 13.6 | 2/5 | never, 330k, never, never, 450k |
| A | bug | 99.997 | 100.0 | 14.5 | 2/5 | 540k, 390k, never, never, never |
| D | bug | 100.0 | 100.0 | 14.2 | 3/5 | 510k, never, 480k, 420k, never |
| E | bug | 99.999 | 100.0 | 15.7 | 4/5 | 360k, 540k, never, 420k, 510k |
| B | bug | 99.997 | 100.0 | 14.0 | 2/5 | never, 480k, 600k, never, never |
| P | bug | 95.6 | 76.2 | 19.4 | 4/5 | 360k, never, 480k, 240k, 450k |
| F | fixed | 58.8 | 6.9 | 55.2 | 5/5 | 90k, 60k, 60k, 60k, 60k |

**Answers to the plan's question.**
- **F separates from C early and in every seed.** In the first 30K bin, every F seed's mean length (40.3 to 42.5) is already above every C seed's (33.2 to 37.4). By the 60-90K bin F is at 60-126 steps while C stays at about 32. All five F seeds pass 50 by 60K (four seeds) or 90K (one seed). The earliest bugged seed passes 50 at 240K (P seed 3), and no other bugged cell passes it before 330K.
- **Bugged-cell episodes almost always end off-track.** C, A, D, E and B end off-track in 99.99% to 100% of episodes over the whole run, and in 100% in the final bin. P (v2 reward, k=4) is the only bugged cell that moves, reaching 76% off-track in the final bin. F falls from 100% to 6.9% off-track, with about 97% lap progress in the final bin.

## 4. E2: the mechanism (run)

Outputs: `e2_terminal.{csv,tex}`, `e2_crash_vs_continue.{csv,tex}` and `e2_condition.txt`. Every number comes from `src.ppo_core.compute_gae` in float64 with gamma = 0.99 and lambda = 0.95. The dones are built with `done_after_reset(fix_dones)`.

- **I3 fixture.** The rewards and values are asserted equal to `tests/test_run_config.py`'s fixture. The terminal advantage is −6.0 with fixed dones and +1.4741 with the bug. The +7.4741 shift splits exactly into gamma·V(s_0') = 4.95 plus 2.5241 of chained next-episode advantage.
- **Terminal grid.** V(s_T) = 5, r_T ∈ {−1, 0, 1}, and V(s_0') − V(s_T) ∈ {−4, −2, 0, 2, 4}. The next episode's first step has zero TD error, so the shift is exactly gamma·V(s_0'). The sign flips in 7 of 15 rows, precisely where r_T < V(s_T) < r_T + gamma·V(s_0').
- **Crash versus continue.** r_crash = −1, r_continue = 1, V(s_T+1) ∈ {1, 3, 5} and V(s_0') ∈ {1, 3, 5, 7}. With fixed dones the crash is never preferred. With the bug it is preferred in 3 of 12 rows, exactly where gamma·(V(s_0') − V(s_T+1)) > 2. The near-boundary row, 1.98 against 2, is not preferred.

**Derived condition:** with the archived dones, crashing at step T beats continuing iff gamma·[V(s_0') − V(s_T+1)] > r_continue − r_crash, whereas with correct dones it wins only iff r_crash > r_continue + gamma·V(s_T+1). In words, the bug makes an earlier crash preferable whenever the critic values a fresh start more than the state the agent would continue into, by more than the one-step reward gap divided by gamma.

This assumes zero subsequent TD errors. With lambda > 0, the crash also inherits gamma·lambda·A(s_0') and the rest of the chained next-episode advantages. That term is zero in expectation under an accurate critic but not in any single sample.

## 5. E3: testbed replication (implemented, not run)

**Run command** (local, 8 performance cores):

```
~/miniconda3/envs/deepracer/bin/python -m analysis.exploratory_dones e3-run --workers 8
~/miniconda3/envs/deepracer/bin/python -m analysis.exploratory_dones e3-analyse
```

- **Jobs.** There are 40: k ∈ {1, 4} × {fixed, bug} × seeds 0-9, ordered seed-major. Records go to `deepracer/sweeps/exploratory/dones/{k1_fixed,k1_bug,k4_fixed,k4_bug}__seed{s}.json`.
- **Configuration.** Each job uses `v8_config(**adopted_overrides, num_frames=k)`. The overrides and the 1,000,000-step budget come from `testbed.sweep.v8_inputs()`, which cross-checks the gate files.
- **No pre-registration guard.** `assert_preregistered` is not called; a test asserts this.
- **Record schema.** Records use `testbed.sweep._run_one`'s schema, including `normalized_distance` through `testbed.endpoint`, plus `archived_dones_bug`, `status: "EXPLORATORY (post-hoc)"` and `plan`.
- **Writes and reuse.** Writes are atomic: a tmp file is written, then `os.replace`. A record is reused only if its config, budget and flag all match. Otherwise the run stops with SystemExit and never overwrites the file.
- **`--budget` and `--limit`.** These are refused unless `--out` is a non-default directory.

**Fixed arms.** The fixed arms are byte-for-byte the T2v8 `k1`/`k4` configurations; a test compares them against `V8_CELL_EXTRAS` and against the recorded `T2v8/k1__seed0.json` config. Another test shows a fixed-arm record equals `testbed.sweep._run_one`'s record for the same job.

**Expected cost.** T2v8 runs took a median of 371 s (k1) and 385 s (k4) per 1M steps. With 8 workers, 40 runs come to about 5 waves, roughly 30-40 minutes.

**Smoke tests** (scratchpad only, nothing written to the declared directory):
- `e3-run --out <scratch>/e3smoke --budget 4096 --limit 2 --workers 2` wrote `k1_fixed__seed0.json` and `k1_bug__seed0.json` through the process pool, and a re-run skipped both.
- `e3-run --budget 4096` with the default output was refused.
- An 8-run, 2048-step set run through `e3-analyse` rendered every table and the figure.

**Analysis.** `e3-analyse` reports IQM normalised distance per arm with its 95% CI (`e3_arms`). The declared differences, each with a 95% stratified-bootstrap percentile CI (`e3_differences`), are:
- (a) IQM(bug) − IQM(fixed), at k=1 and at k=4;
- the observability gain, IQM(k4_fixed) − IQM(k1_fixed);
- (b) the bug's cost minus that gain, cost − gain, at k=1 and at k=4, where cost = IQM(fixed) − IQM(bug).

There are also per-run values (`e3_runs.csv`) and a figure (`e3_testbed`). No labels are applied; a test bans "confirmed", "refuted", "significant" and "p =" from the outputs. When analysing the declared directory, it refuses records at a non-registered budget.

## 6. Tests

`pytest -m "not slow" -q`: **623 passed**, 10 deselected. That is 600 before this work, plus 9 flag tests and 14 analysis tests. `python protocol/build_protocol.py --check` reports "protocol.yaml matches its inputs".

## 7. Concerns

1. **Expectation (b) does not say at which k the bug's cost is measured.** I report both: cost at k=1 − gain, and cost at k=4 − gain. At k=4 the contrast reduces algebraically to IQM(k1_fixed) − IQM(k4_bug). Decide which row (b) refers to before reading the E3 numbers.
2. **E1's time to escape is a single-bin crossing, not the registered escape rule.** The plan asks for the first bin above 50; the registered rule needs two consecutive bins (or a rise). As a result, 17 of 30 bugged seed-runs cross 50 at least once, even though C reproduced the plateau in only 2/5 seeds under the registered rule. These counts are not the verdict's `n_escaped`, and the tables say "seeds with a bin > 50".
3. **The testbed contrast at time-outs is not identical to DeepRacer's** (section 1). The bug arm bootstraps time-outs from V(s_0') where the fixed arm uses V(s_final). DeepRacer F had no time-out bootstrap. Crashes and finishes match the archived semantics exactly.
4. **The testbed crash reward is 0, not negative.** `reward = 0.0 if terminated`. So the testbed is in the r_crash = 0 regime of E2: the bug's crash bonus is gamma·V(s_0') against nothing. This is not a defect, but it bears on how the E3 numbers transfer to DeepRacer.
5. **E3 uses 10 seeds per arm against 20 in the confirmatory T2v8 cells**, as declared. Seeds 0-9 of the fixed arms should reproduce T2v8 `k1`/`k4` seeds 0-9 exactly if they run on the same platform with one thread per worker. That is a cheap sanity check once E3 has run: for example, T2v8 k1 seed 0 has `normalized_distance` 0.6317. A mismatch would mean a platform difference, not a bug in the flag (the default path is pinned by the golden).
6. **The E2 grid shows a 2.2e-16 rounding residue** in the "chained" column for V(s_0') = 1. That is float64 rounding in the zero-TD-error continuation, and the caption says so.
7. **CSV comment line.** The leading `#` line in each CSV means plain `csv.reader` or `pd.read_csv` need it skipped (`comment='#'`).
