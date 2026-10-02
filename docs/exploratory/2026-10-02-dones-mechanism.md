# Exploratory: why fixing `dones` dominates (post-hoc, declared before new data)

**Status.** EXPLORATORY and post-hoc. It is motivated by the Revision 8 DeepRacer outcome (`results-v8`). There, cell F (dones fixed) escaped in 5/5 seeds with about 95% lap progress, while the observability cells barely moved. Nothing here changes or re-labels a confirmatory verdict. This file was committed before any of the runs below existed, and its numbers are reported as exploratory.

**The bug.** After `env.reset()`, the archived trainer set `next_done = 0` (`src/run_config.done_after_reset`). `compute_gae` therefore treats a terminal transition as non-terminal and bootstraps it with the value of the *next episode's first state*:

    delta_T = r_T + gamma * V(s_0') - V(s_T)        (correct: r_T - V(s_T))

When V(s_0') > V(s_T), a crash looks better than its true reward, and terminal advantages can flip sign (-6.0 -> +1.47 on the I3 fixture). The prediction is that the bias favours ending episodes early and holds agents at short episode lengths, whatever they can observe.

## E1. DeepRacer descriptives (no new compute)
From `deepracer/sweeps/rev8/deepracer/*/episodes.csv`, per cell and per 30K-step bin:
- the fraction of episodes ending off-track, the fraction ending by lap completion or truncation, and mean lap progress;
- the first bin where each seed's binned mean episode length exceeds 50 (time to escape).

Question: does F separate from C early and in every seed, and do the bugged cells' episodes end almost always off-track?

## E2. The mechanism, worked analytically
On worked episodes, compute the terminal advantage with and without the bug as a function of V(s_0') - V(s_T) and r_T. State the condition under which the bug makes an earlier crash preferable to continuing. Use exact arithmetic through `compute_gae`; do not assume values.

## E3. Causal replication in the testbed (new runs; the only new data)
Add an `archived_dones_bug: bool = False` argument to `testbed.train.train`. It is off by default and kept outside `TestbedConfig`, so no frozen grid hash changes. The design:
- arms {k=1 blind, k=4 ordered} × {bug, fixed};
- the adopted Revision 8 testbed configuration;
- the registered 1M-step budget;
- seeds 0-9;
- 40 runs.

Results are written to `deepracer/sweeps/exploratory/dones/`. The "fixed" arms are the existing confirmatory configuration. They are re-run here, not borrowed, so the comparison is self-contained.

Declared expectations, stated before the runs:
- (a) the bug lowers the normalised distance in both k=1 and k=4;
- (b) the bug's cost is at least as large as the k=1 to k=4 observability gain.

The analysis reports IQM differences with 95% bootstrap CIs (analysis.stats, seed 0) and applies no significance labels. These runs are exploratory.

## Clarification (committed before any E3 run, 2026-10-02)
Expectation (b) is measured at k=1, the blind case that matches DeepRacer's C (bug) vs F (fixed):
IQM(k1_fixed) − IQM(k1_bug) ≥ IQM(k4_fixed) − IQM(k1_fixed). The k=4 version is reported alongside as secondary.
E1's "time to escape" is the first single 30K bin with mean length > 50. It is not the registered two-consecutive-bin escape rule, and its counts are not the verdicts' `n_escaped`.
Sanity check after E3: the fixed arms (seeds 0-9) should reproduce T2v8 k1/k4 exactly on this machine.
