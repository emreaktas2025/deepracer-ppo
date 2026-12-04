"""
The reset study's main runs: predictions, pass rules, and the table that checks them.

    python -m analysis.reset_main

Status: confirmatory for the reset study. This file was frozen at the tag `prereg-resets-v1`
before any of these runs was made, and `deepracer/resets/main_sweep.py` refuses to train if it
has changed since. It is separate from the 605 registered runs (tag `prereg-v8`). The pilot
(analysis/reset_pilot.py) was exploratory and used other seeds.

The leak is the share of the next episode that GAE lets into the end of the last one: 0 is the
correct trainer, 1 is the bug. Theory is in analysis/reset_theory.py. Its four points are:
an ending pays `leak * gamma * V(start)`, the value of a fresh start (1); with the same reward
on every step, the best policy is unchanged below leak 1 and at leak 1 every policy is worth
the same (2); where ending pays more now, the best policy flips at a leak that can be computed
(3); the value of a fresh start comes in through the TD error (the value channel), and the
advantage carried back from the next episode (the trace channel) adds noise but no bias when
the critic is right (4).

Predictions that count seeds. Each needs at least 16 of 20. "Learns" means the episodes that
ended in the last 10% of training lasted 100 steps or more on average. A random policy lasts
about 22 and a solved one 500.

  CartPole pays 1 on every step, so point 2 applies.
    C1  it learns at leak 0, 0.5 and 0.9;
    C2  it learns at leak 0.99. Scored on its own: point 2 says the best policy is unchanged,
        but the gap between the worst and the best policy is down to 4% of the value;
    C3  it does not learn at leak 1;
    C4  it does not learn at leak 1 when only real endings leak. A time-out that keeps its
        correct bootstrap does not change point 2. If no episode reaches the time limit this
        is the same computation as C3 and adds nothing to it; the report says how many seeds
        that was;
    C5  it does not learn with the value channel alone, and it learns with the trace channel
        alone (point 4). The second half is the riskier one: point 4 needs the critic to be
        right, and early in training it is not.
  CartPole with a penalty for falling (deepracer/resets/cartpole.py). With a penalty the
  reward is no longer the same on every step, so falling less is better again at leak 1.
    C6  each of the three variants learns with the correct trainer (a check on the task);
    C7  each learns at leak 1. Theory also says step reward 1 and step reward 0 are the same
        problem at leak 1. Whether they train alike is reported, not predicted.

  CartPole at leak 1 ends up lasting about 12 steps, fewer than a random policy. Point 2 does
  not explain that: it says there is nothing to learn, not that the agent gets worse. In the
  pilot's seeds the damage was done in the first 5% of training, while the critic was still
  climbing from 0 to 1 / (1 - gamma) = 50. During the climb it valued the last state before
  a fall above a fresh start (9 of 10 seeds), where the true difference at leak 1 is zero.
  Heading for a fall then looks like progress. If that is the cause, on new seeds:
    C8  at leak 1, in the first 5% of training, the critic's value of a fresh start minus
        its value of the last state before an episode end is below zero.

Predictions that compare two settings. Each says one interquartile mean is higher than
another. The ten are tested together with Holm's correction at 5%, one-sided, with the
bootstrap in analysis/stats.py.

  Acrobot costs 1 a step until the goal. At leak 1 reaching the goal still saves one step's
  cost per episode, so a weak signal is left.
    F1  the final-window return is lower at leak 1 than at leak 0 (the pilot's result).
  LunarLander. Once the agent is competent a fresh start is worth a large positive amount, so
  by point 1 the leak pays for ending an episode. The correct trainer has no such pressure and
  in the pilot it hovered to the time limit in most late episodes.
    F2  the final-window return is lower at leak 1 than at leak 0 (the pilot's result);
    F3  late episodes (the last 30% of training) are shorter at leak 0.5, 0.9, 0.99 and 1
        than at leak 0. Four comparisons. The return at the in-between leaks is not predicted:
        ending sooner can mean landing sooner or crashing sooner;
    F4  late episodes are shorter than at leak 0 when only real endings leak;
    F5  late episodes are shorter than at leak 0 with the value channel alone, and longer with
        the trace channel alone than with the value channel alone (point 4).
  CartPole, the early damage again. If the policy is pushed to one side during the critic's
  climb, it loses entropy faster than a policy that is learning to balance:
    F6  the policy's entropy in the first 5% of training is lower at leak 1 than at leak 0.

Everything else in the table is reported without a prediction.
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

from analysis import stats  # noqa: E402
from resets.main_sweep import BENCHMARKS, LEAKS, RAW, SEEDS, VARIANTS, settings  # noqa: E402

OUT = REPO / 'results' / 'resets'
NEED = 16                   # of 20 seeds. If each seed were a coin flip, 16 or more comes up 0.6% of the time
LEARNED = 100.0             # mean length of the episodes that ended in the last 10% of training
LATE = slice(14, 20)        # the last 30% of training, in the 20-slice curve
ALPHA = 0.05                # family-wise, one-sided
CARTPOLE, ACROBOT, LANDER = BENCHMARKS


def key(env: str, leak: float = 0.0, leak_at: str = 'all', channel: str = 'both') -> tuple:
    return env, leak, leak_at, channel


def learned(record: dict) -> bool:
    return record['final_window_length'] >= LEARNED


def at_least(flags, need: int = NEED) -> dict:
    flags = list(flags)
    return dict(count=sum(flags), of=len(flags), passed=sum(flags) >= need)


def late_length(record: dict) -> float:
    """Mean episode length over the last 30% of training (the mean of its slices' means)."""
    return float(np.mean([x for x in record['curve']['length'][LATE] if x is not None]))


def climb_gap(record: dict) -> float:
    """In the first 5% of training: the critic's value of a fresh start minus its value of the
    last state before an episode end."""
    return record['curve']['start_value'][0] - record['curve']['end_value'][0]


def early_entropy(record: dict) -> float:
    return record['curve']['entropy'][0]


def final_return(record: dict) -> float:
    return record['final_window_return']


def count_predictions() -> dict:
    """name -> (setting, whether a run counts). Each needs NEED of the setting's seeds."""
    no = lambda record: not learned(record)        # noqa: E731
    out = {
        'CartPole learns with the correct trainer': (key(CARTPOLE), learned),
        'CartPole learns at leak 0.5': (key(CARTPOLE, 0.5), learned),
        'CartPole learns at leak 0.9': (key(CARTPOLE, 0.9), learned),
        'CartPole learns at leak 0.99': (key(CARTPOLE, 0.99), learned),
        'CartPole does not learn at leak 1': (key(CARTPOLE, 1.0), no),
        'CartPole does not learn at leak 1 when only real endings leak': (key(CARTPOLE, 1.0, 'terminations'), no),
        'CartPole does not learn with the value channel alone': (key(CARTPOLE, 1.0, 'terminations', 'value'), no),
        'CartPole learns with the trace channel alone': (key(CARTPOLE, 1.0, 'terminations', 'trace'), learned),
    }
    for env in VARIANTS:
        out[f'{env} learns with the correct trainer'] = (key(env), learned)
        out[f'{env} learns at leak 1'] = (key(env, 1.0), learned)
    out['CartPole at leak 1: early on, the critic values the state before a fall above a fresh start'] = (
        key(CARTPOLE, 1.0), lambda record: climb_gap(record) < 0)
    return out


def comparisons() -> dict:
    """name -> (measure, the setting predicted higher, the setting predicted lower)."""
    out = {
        'Acrobot: the return is lower at leak 1': (final_return, key(ACROBOT), key(ACROBOT, 1.0)),
        'LunarLander: the return is lower at leak 1': (final_return, key(LANDER), key(LANDER, 1.0)),
    }
    for leak in LEAKS[1:]:
        out[f'LunarLander: late episodes are shorter at leak {leak:g}'] = (late_length, key(LANDER), key(LANDER, leak))
    out.update({
        'LunarLander: late episodes are shorter when only real endings leak':
            (late_length, key(LANDER), key(LANDER, 1.0, 'terminations')),
        'LunarLander: late episodes are shorter with the value channel alone':
            (late_length, key(LANDER), key(LANDER, 1.0, 'terminations', 'value')),
        'LunarLander: late episodes are longer with the trace channel alone than with the value channel alone':
            (late_length, key(LANDER, 1.0, 'terminations', 'trace'), key(LANDER, 1.0, 'terminations', 'value')),
        'CartPole: early entropy is lower at leak 1': (early_entropy, key(CARTPOLE), key(CARTPOLE, 1.0)),
    })
    return out


def verdicts(cells: dict) -> dict:
    counts = {name: at_least(test(r) for r in cells[setting]) for name, (setting, test) in count_predictions().items()}
    pairs = {name: ([measure(r) for r in cells[high]], [measure(r) for r in cells[low]])
             for name, (measure, high, low) in comparisons().items()}
    return dict(counts=counts, family=stats.holm_family(pairs, ALPHA))


def same_runs(a: list, b: list) -> int:
    """How many seeds gave the same run in two settings: the same number of episodes, with the
    same lengths all the way through training."""
    return sum(x['episodes'] == y['episodes'] and x['final_window_length'] == y['final_window_length']
               and x['curve']['length'] == y['curve']['length'] for x, y in zip(a, b))


def load() -> dict:
    """{(env, leak, leak_at, channel): [records, in seed order]}"""
    cells: dict = {}
    for path in sorted(RAW.glob('*.json')):
        rec = json.loads(path.read_text())
        pv = rec['provenance']
        cells.setdefault(key(pv['env'], pv['leak'], pv['leak_at'], pv['channel']), []).append(rec)
    return {k: sorted(v, key=lambda r: r['provenance']['seed']) for k, v in cells.items()}


def _complete(cells: dict) -> None:
    for s in settings():
        got = len(cells.get(key(s['env'], s['leak'], s['leak_at'], s['channel']), ()))
        if got != len(SEEDS):
            raise SystemExit(f"{s['env']} leak {s['leak']} {s['leak_at']} {s['channel']}: {got} of {len(SEEDS)} runs. "
                             'The predictions are scored on the full grid only.')


SETUP = ('system', 'machine', 'python', 'torch', 'numpy', 'gymnasium')


def setup(cells: dict) -> tuple[dict, int]:
    """(the one machine type and set of library versions every run was made with, how many
    processor models that covered). Every comparison is between settings, so a setting that
    ran on other hardware or another library version could not be told from a real effect.
    Processor models of one type may differ: the job shards spread every setting over all of
    them (resets.main_sweep.shard)."""
    made = [r['made_on'] for records in cells.values() for r in records]
    setups = {tuple(m[k] for k in SETUP) for m in made}
    if len(setups) != 1:
        raise SystemExit('the runs were made with more than one setup: ' + '; '.join(' '.join(x) for x in sorted(setups)))
    return dict(zip(SETUP, setups.pop())), len({m['cpu'] for m in made})


def table(cells: dict) -> list[str]:
    lines = ['| Environment | Leak | Leaks at | Channel | Final-window return (IQM, 95% interval) | '
             'Final-window length (IQM) | Late length (IQM) | Runs that learned |', '|---|---|---|---|---|---|---|---|']
    for s in settings():
        records = cells[key(s['env'], s['leak'], s['leak_at'], s['channel'])]
        mid, lo, hi = stats.iqm_ci([final_return(r) for r in records])
        cartpole = s['env'].startswith('CartPole')
        lines.append(f"| {s['env']} | {s['leak']:g} | {s['leak_at']} | {s['channel']} | {mid:.1f} ({lo:.1f} to {hi:.1f}) | "
                     f"{stats.iqm([r['final_window_length'] for r in records]):.0f} | "
                     f"{stats.iqm([late_length(r) for r in records]):.0f} | "
                     f"{sum(learned(r) for r in records) if cartpole else ''} |")
    return lines


def report(cells: dict) -> str:
    _complete(cells)
    on, cpus = setup(cells)
    v = verdicts(cells)
    lines = ['# Reset study: main runs', '',
             'Twenty seeds per setting. Predictions and pass rules were frozen at `prereg-resets-v1`. '
             'Generated by `python -m analysis.reset_main`.', '',
             f"Every run was made on {on['system']} {on['machine']} ({cpus} processor model{'s' if cpus != 1 else ''}) with "
             f"Python {on['python']}, torch {on['torch']}, numpy {on['numpy']} and gymnasium {on['gymnasium']}.", '',
             *table(cells), '',
             '## Predictions that count seeds', '', f'Each needs {NEED} of {len(SEEDS)}.', '',
             '| Prediction | Result | Passed |', '|---|---|---|']
    lines += [f"| {name} | {c['count']} of {c['of']} | {'yes' if c['passed'] else 'no'} |" for name, c in v['counts'].items()]
    same = same_runs(cells[key(CARTPOLE, 1.0)], cells[key(CARTPOLE, 1.0, 'terminations')])
    lines += ['', f'CartPole at leak 1: leaking at every ending and at real endings only were the same run in {same} of '
              f'{len(SEEDS)} seeds.']
    lines += ['', '## Predictions that compare two settings', '',
              f'Tested together, Holm-corrected, one-sided at {ALPHA:g}. The difference is the first setting minus '
              'the second in interquartile means, with the interval at the level its place in the family gives it.', '',
              '| Prediction | Difference (interval) | p | Passed |', '|---|---|---|---|']
    lines += [f"| {name} | {f['diff']:.2f} ({f['lo']:.2f} to {f['hi']:.2f}) | {f['p']:.4f} | {'yes' if f['holds'] else 'no'} |"
              for name, f in v['family'].items()]
    return '\n'.join(lines) + '\n'


def main() -> None:
    text = report(load())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'main.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
