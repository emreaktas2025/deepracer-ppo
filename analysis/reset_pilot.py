"""
The reset study's pilot: predictions, pass rules, and the table that checks them.

    python -m analysis.reset_pilot

Status: exploratory. Ten seeds per setting, not registered with the 605 runs. The predictions
below were written from analysis/reset_theory.py and committed before any pilot run was made
(see the git history of this file), so they could not be fitted to the results.

Where each prediction comes from. With the leak, the trainer solves a problem in which every
ending pays `leak * gamma * V(start)`, the value of a fresh start (reset_theory, point 1).

  toy-10       Sprinting pays 10 and ends the episode; cruising pays 1 a step for as long as it
               lasts. Theory: cruise below leak 0.816, sprint above. The two nearest settings
               (0.78, 0.86) are on the predicted sides but close, where the advantage of the
               better action is small, so they are scored separately.
  toy-1        Every step pays 1. Theory: cruising stays best for every leak below 1, and at
               leak 1 the two actions are worth exactly the same, so nothing should pull the
               agent either way.
  cartpole     Every step pays 1, as in toy-1. At leak 1 every policy has the same value, so the
               agent should not learn to balance.
  acrobot      Every step costs 1 until the goal. At leak 1 reaching the goal still saves one
               step's cost per episode, so a weak signal survives. Direction predicted (worse),
               size not.
  lunarlander  Early in training a fresh start is worth a large negative amount, so the leak
               makes ending an episode look costly and hovering to the time limit look good.
               Predicted: more episodes run to the time limit in the first 30% of training, and
               a lower final score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / 'deepracer'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analysis.reset_theory import sprint_threshold  # noqa: E402
from analysis.stats import bootstrap_ci, iqm_ci, iqm_diff_ci  # noqa: E402

RAW = REPO / 'deepracer' / 'sweeps' / 'resets' / 'pilot'
OUT = REPO / 'results' / 'exploratory' / 'resets'
NEED = 8                    # of 10 seeds, for a count-based prediction to pass
EARLY_BINS = 6              # the first 30% of training, in the 20-slice curve
CARTPOLE_NOT_LEARNED = 100  # a random policy scores about 22, a solved one 500


def cruises(record: dict, horizon: int) -> bool:
    """Whether the final policy, run greedily, cruises. Cruising runs to the time limit and
    collects one reward per step; sprinting ends on the first step."""
    return record['eval_return'] >= horizon


def at_least(flags, need: int = NEED) -> dict:
    flags = list(flags)
    return dict(count=sum(flags), of=len(flags), passed=sum(flags) >= need)


def load() -> dict:
    """{(env, leak): [records, in seed order]}"""
    cells: dict = {}
    for path in sorted(RAW.glob('*.json')):
        rec = json.loads(path.read_text())
        cells.setdefault((rec['provenance']['env'], rec['provenance']['leak']), []).append(rec)
    return {k: sorted(v, key=lambda r: r['provenance']['seed']) for k, v in cells.items()}


def _final(records) -> list[float]:
    return [r['final_window_return'] for r in records]


def _early_full_length(records) -> list[float]:
    """Share of episodes that ran to the time limit, averaged over the first 30% of training."""
    return [float(np.mean([x for x in r['curve']['full_length'][:EARLY_BINS] if x is not None])) for r in records]


def _lower(bug, correct) -> dict:
    """Is the bug arm lower? IQM difference (bug minus correct) with a 95% bootstrap interval."""
    difference, lo, hi = iqm_diff_ci(bug, correct)
    return dict(difference=difference, lo=lo, hi=hi, passed=hi < 0)


def _higher_mean(bug, correct) -> dict:
    difference, lo, hi = bootstrap_ci(lambda a, b: float(np.mean(a) - np.mean(b)), bug, correct)
    return dict(difference=difference, lo=lo, hi=hi, passed=lo > 0)


def verdicts(cells: dict) -> dict:
    """Every prediction with what it needed and what happened."""
    horizon = lambda env: cells[(env, 0.0)][0]['provenance']['horizon']    # noqa: E731
    cruise = lambda env, leak: [cruises(r, horizon(env)) for r in cells[(env, leak)]]      # noqa: E731
    sprint = lambda env, leak: [not c for c in cruise(env, leak)]                          # noqa: E731
    r10, r1 = 'SprintOrCruise-R10', 'SprintOrCruise-R1'
    out = {
        'toy-10 below the threshold cruises': {leak: at_least(cruise(r10, leak)) for leak in (0.0, 0.5, 0.7)},
        'toy-10 above the threshold sprints': {leak: at_least(sprint(r10, leak)) for leak in (0.95, 1.0)},
        'toy-10 close to the threshold': {0.78: at_least(cruise(r10, 0.78)), 0.86: at_least(sprint(r10, 0.86))},
        'toy-1 cruises below leak 1': {leak: at_least(cruise(r1, leak)) for leak in (0.0, 0.5, 0.9, 0.99)},
        'toy-1 has no pull at leak 1': {1.0: dict(count=sum(cruise(r1, 1.0)), of=len(cruise(r1, 1.0)),
                                                  passed=sum(cruise(r1, 1.0)) < NEED)},
        'cartpole does not learn at leak 1': {1.0: at_least([x < CARTPOLE_NOT_LEARNED for x in _final(cells[('CartPole-v1', 1.0)])])},
        'acrobot is worse at leak 1': {1.0: _lower(_final(cells[('Acrobot-v1', 1.0)]), _final(cells[('Acrobot-v1', 0.0)]))},
        'lunarlander is worse at leak 1': {1.0: _lower(_final(cells[('LunarLander-v3', 1.0)]), _final(cells[('LunarLander-v3', 0.0)]))},
        'lunarlander runs to the time limit more often early on': {1.0: _higher_mean(
            _early_full_length(cells[('LunarLander-v3', 1.0)]), _early_full_length(cells[('LunarLander-v3', 0.0)]))},
    }
    return out


def table(cells: dict) -> list[str]:
    lines = ['| Environment | Leak | Runs | Final-window return (IQM, 95% interval) | Greedy policy return (mean) | '
             'Ran to the time limit, first 30% |', '|---|---|---|---|---|---|']
    for (env, leak), records in sorted(cells.items()):
        mid, lo, hi = iqm_ci(_final(records))
        lines.append(f"| {env} | {leak:.2f} | {len(records)} | {mid:.1f} ({lo:.1f} to {hi:.1f}) | "
                     f"{np.mean([r['eval_return'] for r in records]):.1f} | {np.mean(_early_full_length(records)):.2f} |")
    return lines


def report(cells: dict) -> str:
    lines = ['# Reset pilot', '', 'Exploratory. Ten seeds per setting. Generated by `python -m analysis.reset_pilot`.', '',
             f'Predicted switch for sprint reward 10 at discount 0.98: leak {sprint_threshold(10.0, 0.98):.3f}.', '',
             *table(cells), '', '## Predictions', '', '| Prediction | Leak | Result | Passed |', '|---|---|---|---|']
    for name, by_leak in verdicts(cells).items():
        for leak, v in by_leak.items():
            got = (f"{v['count']} of {v['of']} seeds" if 'count' in v
                   else f"difference {v['difference']:.2f} ({v['lo']:.2f} to {v['hi']:.2f})")
            lines.append(f"| {name} | {leak:.2f} | {got} | {'yes' if v['passed'] else 'no'} |")
    return '\n'.join(lines) + '\n'


def main() -> None:
    cells = load()
    text = report(cells)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'pilot.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
