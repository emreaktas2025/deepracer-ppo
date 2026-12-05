"""
The reset study's main runs, looked at again after they were scored.

    python -m analysis.reset_followup

Status: exploratory. Nothing in this file was predicted. I wrote it after
analysis/reset_main.py (frozen at `prereg-resets-v1`) had scored the 600 runs, to look into
two things its table raised. It reads the same records and makes no new run.

  Two predictions failed. LunarLander's late episodes were predicted to be shorter at leak 0.5
  and 0.9 than with the correct trainer, and they were not. The first table shows how late
  episodes went under each setting: how many ran to the time limit, what the ones that ended
  early scored, what the critic said a fresh start was worth, and what the final policy
  scores when it is run greedily. The second gives each leak's difference from the correct
  trainer.

  The trace part of the leak looked harmless and the value part looked like the whole bug.
  The third table puts numbers on that for all three benchmarks, and counts the seeds in
  which two settings turned out to be the same computation.

The intervals here are plain 95% bootstrap intervals. They are not corrected for how many
there are and none was planned, so they describe what happened. They do not test anything.
"""
from __future__ import annotations

import numpy as np

from analysis import reset_main as rm
from analysis import stats
from analysis.reset_main import ACROBOT, BENCHMARKS, CARTPOLE, LANDER, LATE, LEAKS, SEEDS, key

OUT = rm.REPO / 'results' / 'exploratory' / 'resets'
REAL_ENDINGS = dict(leak=1.0, leak_at='terminations')


def late(record: dict, name: str) -> float | None:
    """Mean of one of a run's curves over the last 30% of training. None if it has no value
    there, which happens to the return of early endings when every late episode timed out."""
    values = [x for x in record['curve'][name][LATE] if x is not None]
    return float(np.mean(values)) if values else None


# column -> (what it is for one run, how to print it)
LANDER_COLUMNS = {
    'Ran to the time limit': (lambda r: late(r, 'full_length'), '.2f'),
    'Return of the episodes that ended early': (lambda r: late(r, 'early_end_return'), '.1f'),
    'Episode length': (rm.late_length, '.0f'),
    "Critic's value of a fresh start": (lambda r: late(r, 'start_value'), '.1f'),
    'Greedy return of the final policy': (lambda r: r['eval_return'], '.1f'),
}
LANDER_SETTINGS = {
    'Correct trainer': key(LANDER),
    **{f'Leak {leak:g}': key(LANDER, leak) for leak in LEAKS[1:-1]},
    'Leak 1 (the bug)': key(LANDER, 1.0),
    'Leak 1, real endings only': key(LANDER, **REAL_ENDINGS),
    'Value part alone': key(LANDER, **REAL_ENDINGS, channel='value'),
    'Trace part alone': key(LANDER, **REAL_ENDINGS, channel='trace'),
}


def lander_rows(cells: dict) -> list[dict]:
    """One row per LunarLander setting: the interquartile mean of each column over its runs."""
    rows = []
    for label, setting in LANDER_SETTINGS.items():
        row = {'Setting': label}
        for column, (measure, _) in LANDER_COLUMNS.items():
            row[column] = stats.iqm([x for x in map(measure, cells[setting]) if x is not None])
        rows.append(row)
    return rows


def difference(cells: dict, measure, first: tuple, second: tuple) -> dict:
    """Interquartile mean of `first` minus that of `second`, with a plain 95% interval, and the
    number of seeds in which the two settings were the same run."""
    a, b = cells[first], cells[second]
    diff, lo, hi = stats.iqm_diff_ci([measure(r) for r in a], [measure(r) for r in b])
    return dict(diff=diff, lo=lo, hi=hi, same=rm.same_runs(a, b))


def _interval(d: dict, fmt: str) -> str:
    return f"{d['diff']:+{fmt}} ({d['lo']:+{fmt}} to {d['hi']:+{fmt}})"


def lander_table(cells: dict) -> list[str]:
    lines = ['| ' + ' | '.join(['Setting', *LANDER_COLUMNS]) + ' |', '|' + '---|' * (1 + len(LANDER_COLUMNS))]
    for row in lander_rows(cells):
        lines.append('| ' + ' | '.join([row['Setting'], *(f'{row[c]:{fmt}}' for c, (_, fmt) in LANDER_COLUMNS.items())]) + ' |')
    return lines


LEAK_COLUMNS = {
    'Ran to the time limit': LANDER_COLUMNS['Ran to the time limit'],
    'Episode length': LANDER_COLUMNS['Episode length'],
    'Final-window return': (rm.final_return, '.1f'),
    'Greedy return of the final policy': LANDER_COLUMNS['Greedy return of the final policy'],
}


def leak_table(cells: dict) -> list[str]:
    """LunarLander at each leak minus the correct trainer."""
    lines = ['| Leak | ' + ' | '.join(LEAK_COLUMNS) + ' |', '|' + '---|' * (1 + len(LEAK_COLUMNS))]
    for leak in LEAKS[1:]:
        cols = [_interval(difference(cells, measure, key(LANDER, leak), key(LANDER)), fmt)
                for measure, fmt in LEAK_COLUMNS.values()]
        lines.append(f'| {leak:g} | ' + ' | '.join(cols) + ' |')
    return lines


def part_comparisons(env: str) -> dict:
    """name -> (first setting, second setting). All at leak 1 except the correct trainer."""
    return {
        'Trace part alone, minus the correct trainer': (key(env, **REAL_ENDINGS, channel='trace'), key(env)),
        'Value part alone, minus both parts': (key(env, **REAL_ENDINGS, channel='value'), key(env, **REAL_ENDINGS)),
        'Real endings only, minus every ending': (key(env, **REAL_ENDINGS), key(env, 1.0)),
    }


def part_table(cells: dict) -> list[str]:
    lines = ['| Environment | Comparison | Difference in final-window return (95% interval) | Same run |', '|---|---|---|---|']
    for env in BENCHMARKS:
        for name, (first, second) in part_comparisons(env).items():
            d = difference(cells, rm.final_return, first, second)
            lines.append(f"| {env} | {name} | {_interval(d, '.1f')} | {d['same']} of {len(SEEDS)} |")
    return lines


def report(cells: dict) -> str:
    rm._complete(cells)
    return '\n'.join([
        '# Reset study: a second look at the main runs', '',
        'Exploratory. Nothing here was predicted. It reads the 600 main runs after they were scored. '
        'Generated by `python -m analysis.reset_followup`.', '',
        'Every number is an interquartile mean over 20 seeds. Intervals are plain 95% bootstrap intervals, '
        'not corrected for how many there are.', '',
        '## How LunarLander episodes went late in training', '',
        'The last 30% of training, except the greedy return, which is the final policy run without sampling.', '',
        *lander_table(cells), '',
        '## LunarLander at each leak, minus the correct trainer', '',
        *leak_table(cells), '',
        '## The two parts of the leak', '',
        'Leak 1 throughout. "Same run" counts the seeds in which the two settings had the same number of '
        'episodes with the same lengths all the way through training.', '',
        *part_table(cells), '',
        f'On {CARTPOLE} the return is the number of steps balanced. On {ACROBOT} it falls by 1 for every '
        'step before the goal.', ''])


def main() -> None:
    text = report(rm.load())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'main_followup.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
