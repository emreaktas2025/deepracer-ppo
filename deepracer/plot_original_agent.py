"""
Figures for the original agent (the one trained before the study).

    cd deepracer && python plot_original_agent.py

plots/evaluation_matrix.png and plots/adaptation_lift.png are rebuilt from the JSON files in
evaluations/, which are in this repository.

The three training-curve figures (plots/training_*.png) need the TensorBoard logs under runs/,
which are not in this repository, so they are skipped when runs/ is missing. For those:
v1 runs (timestamp < Apr 28 2026) are ignored. The wide time trial has two v2 runs that
together span ~700k steps (the first was cut at ~559k, the second resumed from checkpoint);
these are stitched on the x-axis to flow continuously.
"""

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RUNS_DIR  = Path('runs')
EVALS_DIR = Path('evaluations')
PLOTS_DIR = Path('plots')

DPI       = 300
EMA_ALPHA = 0.1
V2_CUTOFF_TS = 1777357200  # Apr 28 2026 — earlier runs are v1, dropped

TRAINING_TAGS = [
    ('charts/episodic_return', 'Episodic return'),
    ('charts/progress',        'Episode progress (%)'),
    ('losses/entropy',         'Policy entropy'),
]

PHASE_COLORS = {
    'time_trial_wide':         '#1f77b4',
    'time_trial_track':        '#2ca02c',
    'time_trial_vegas':        '#d62728',
    'obstacle_avoidance':      '#1f77b4',
    'obstacle_avoidance_track':'#2ca02c',
    'obstacle_avoidance_vegas':'#d62728',
    'head_to_bot':             '#1f77b4',
    'head_to_bot_track':       '#2ca02c',
    'head_to_bot_vegas':       '#d62728',
}

PHASE_LABELS = {
    'time_trial_wide':         'wide',
    'time_trial_track':        'track',
    'time_trial_vegas':        'Vegas',
    'obstacle_avoidance':      'wide',
    'obstacle_avoidance_track':'track',
    'obstacle_avoidance_vegas':'Vegas',
    'head_to_bot':             'wide',
    'head_to_bot_track':       'track',
    'head_to_bot_vegas':       'Vegas',
}

RACE_COLORS = {
    'time_trial':         '#1f77b4',
    'obstacle_avoidance': '#ff7f0e',
    'head_to_bot':        '#2ca02c',
}

RACE_LABELS = {
    'time_trial':         'Time-Trial',
    'obstacle_avoidance': 'Object-Avoidance',
    'head_to_bot':        'Head-to-Bot',
}

TRACKS = ['reInvent2019_wide', 'reInvent2019_track', 'Vegas_track']
TRACK_SHORT = {'reInvent2019_wide': 'wide', 'reInvent2019_track': 'track', 'Vegas_track': 'Vegas'}


def v2_runs_for(experiment_name: str):
    """v2 run dirs for an experiment, sorted by timestamp."""
    candidates = []
    for path in sorted(glob.glob(str(RUNS_DIR / f'deepracer-v0__{experiment_name}__*'))):
        ts = int(Path(path).name.split('__')[-1])
        if ts >= V2_CUTOFF_TS:
            candidates.append((ts, path))
    return [p for _, p in sorted(candidates)]


def load_scalars(run_dir: str, tags):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(run_dir, size_guidance={'scalars': 0})
    ea.Reload()
    available = set(ea.Tags().get('scalars', []))
    out = {}
    for tag in tags:
        if tag not in available:
            continue
        events = ea.Scalars(tag)
        if not events:
            continue
        steps = np.array([e.step for e in events], dtype=float)
        values = np.array([e.value for e in events], dtype=float)
        out[tag] = (steps, values)
    return out


def stitched_scalars(experiment_name: str):
    """Concatenate v2 runs end-to-end, offsetting each run's step counter by
    the cumulative max step of earlier runs. Drops <100-episode runs as aborts."""
    tags = [t for t, _ in TRAINING_TAGS]
    out = {tag: ([], []) for tag in tags}
    cumulative_offset = 0.0
    for run in v2_runs_for(experiment_name):
        scalars = load_scalars(run, tags)
        if not scalars:
            continue
        ref_tag = 'charts/episodic_return'
        if ref_tag in scalars and len(scalars[ref_tag][0]) < 100:
            continue
        max_step = 0.0
        for tag, (s, v) in scalars.items():
            out[tag][0].append(s + cumulative_offset)
            out[tag][1].append(v)
            if len(s):
                max_step = max(max_step, float(s.max()))
        cumulative_offset += max_step
    final = {}
    for tag, (steps_list, vals_list) in out.items():
        if not steps_list:
            continue
        final[tag] = (np.concatenate(steps_list), np.concatenate(vals_list))
    return final


def ema(values: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    if len(values) == 0:
        return values
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def _save(fig, out_path: Path):
    PLOTS_DIR.mkdir(exist_ok=True)
    fig.savefig(out_path, format='png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'[ok] wrote {out_path}')


def plot_training_grid(experiments, phase_titles, title, out_path: Path):
    """Grid of (metric × phase): rows = return / progress / entropy, cols = phases."""
    n_phases = len(experiments)
    fig, axes = plt.subplots(len(TRAINING_TAGS), n_phases,
                             figsize=(4.6 * n_phases, 3.4 * len(TRAINING_TAGS)),
                             squeeze=False)
    # Shared y-limits per metric so phases are visually comparable.
    ylims = {}
    phase_data_cache = {exp: stitched_scalars(exp) for exp in experiments}
    for tag, _ in TRAINING_TAGS:
        all_vals = []
        for exp in experiments:
            d = phase_data_cache[exp]
            if tag in d:
                all_vals.append(d[tag][1])
        if all_vals:
            concat = np.concatenate(all_vals)
            vmin, vmax = float(concat.min()), float(concat.max())
            span = vmax - vmin if vmax > vmin else max(abs(vmax), 1.0)
            ylims[tag] = (vmin - 0.08 * span, vmax + 0.08 * span)

    for col, (exp, phase_title) in enumerate(zip(experiments, phase_titles)):
        data = phase_data_cache[exp]
        color = PHASE_COLORS.get(exp, '#444444')
        for row, (tag, ylabel) in enumerate(TRAINING_TAGS):
            ax = axes[row][col]
            if tag in data:
                steps, values = data[tag]
                ax.plot(steps / 1000, values, color=color, alpha=0.18, linewidth=0.6)
                ax.plot(steps / 1000, ema(values), color=color, linewidth=1.8)
            if tag in ylims:
                ax.set_ylim(*ylims[tag])
            if row == 0:
                ax.set_title(phase_title, fontsize=11, fontweight='bold')
            if row == len(TRAINING_TAGS) - 1:
                ax.set_xlabel('Training step (thousands)')
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.00)
    fig.tight_layout()
    _save(fig, out_path)


EVAL_JSONS = {
    'time_trial':         EVALS_DIR / 'time_trial'  / 'time_trial-ppo_agent.json',
    'obstacle_avoidance': EVALS_DIR / 'oa'          / 'obstacle_avoidance-ppo_agent.json',
    'head_to_bot':        EVALS_DIR / 'h2b'         / 'head_to_bot-ppo_agent.json',
    'baseline_oa':        EVALS_DIR / 'baseline_oa' / 'obstacle_avoidance-ppo_agent.json',
    'baseline_h2b':       EVALS_DIR / 'baseline_h2b'/ 'head_to_bot-ppo_agent.json',
}


def load_eval(key):
    p = EVAL_JSONS[key]
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def progress_stats(eval_data, track):
    """(mean, std, lap_count) for one (race, track) cell."""
    if eval_data is None or track not in eval_data:
        return None
    progress = eval_data[track]['progress']
    if not progress:
        return None
    arr = np.array(progress, dtype=float)
    laps = int(np.sum(arr >= 99.0))
    return float(arr.mean()), float(arr.std()), laps


def plot_evaluation_matrix(out_path: Path):
    races = ['time_trial', 'obstacle_avoidance', 'head_to_bot']
    data = {race: load_eval(race) for race in races}

    fig, ax = plt.subplots(figsize=(10, 5.2))
    n_races = len(races)
    bar_w = 0.26
    x = np.arange(len(TRACKS))

    for i, race in enumerate(races):
        means, stds, laps = [], [], []
        for tr in TRACKS:
            stats = progress_stats(data[race], tr)
            if stats is None:
                means.append(0); stds.append(0); laps.append(0)
            else:
                m, s, lc = stats
                means.append(m); stds.append(s); laps.append(lc)
        offset = (i - (n_races - 1) / 2) * bar_w
        bars = ax.bar(x + offset, means, bar_w, yerr=stds, capsize=3,
                      label=RACE_LABELS[race], color=RACE_COLORS[race],
                      edgecolor='black', linewidth=0.6, alpha=0.9)
        for xi, bar, m, s, lc in zip(x, bars, means, stds, laps):
            label = f'{lc}/5L' if lc > 0 else ''
            if label:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        m + s + 2,
                        label, ha='center', va='bottom',
                        fontsize=8.5, fontweight='bold')

    ax.axhline(100, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.text(len(TRACKS) - 0.5, 101, 'lap complete', fontsize=8, color='gray',
            ha='right', va='bottom')
    ax.set_xticks(x)
    ax.set_xticklabels([TRACK_SHORT[t] for t in TRACKS])
    ax.set_xlabel('Track')
    ax.set_ylabel('Mean progress over 5 evaluation episodes (%)')
    ax.set_title('Final-policy evaluation: mean lap progress on 5 episodes per (race-type × track) cell\n'
                 '(error bars = ±1 std across the 5 episodes; "N/5L" = N completed laps in those 5 episodes)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
    fig.tight_layout()
    _save(fig, out_path)


def plot_adaptation_lift(out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    pairs = [
        ('obstacle_avoidance', 'baseline_oa',  axes[0], 'Object-Avoidance'),
        ('head_to_bot',        'baseline_h2b', axes[1], 'Head-to-Bot'),
    ]
    bar_w = 0.36
    x = np.arange(len(TRACKS))

    for adapted_key, baseline_key, ax, title in pairs:
        adapted = load_eval(adapted_key)
        baseline = load_eval(baseline_key)
        b_means, b_stds, a_means, a_stds, deltas = [], [], [], [], []
        for tr in TRACKS:
            bs = progress_stats(baseline, tr)
            ad = progress_stats(adapted, tr)
            bm = bs[0] if bs else 0.0; bsd = bs[1] if bs else 0.0
            am = ad[0] if ad else 0.0; asd = ad[1] if ad else 0.0
            b_means.append(bm); b_stds.append(bsd)
            a_means.append(am); a_stds.append(asd)
            deltas.append(am - bm)

        ax.bar(x - bar_w/2, b_means, bar_w, yerr=b_stds, capsize=3,
               label='Time-trial agent (no fine-tune)', color='#bbbbbb',
               edgecolor='black', linewidth=0.6)
        ax.bar(x + bar_w/2, a_means, bar_w, yerr=a_stds, capsize=3,
               label='Fine-tuned', color=RACE_COLORS[adapted_key],
               edgecolor='black', linewidth=0.6, alpha=0.9)

        for xi, am, asd, d in zip(x, a_means, a_stds, deltas):
            sign = '+' if d >= 0 else ''
            color = '#2ca02c' if d > 0 else ('#d62728' if d < 0 else '#666666')
            ax.text(xi + bar_w/2, am + asd + 2,
                    f'{sign}{d:.1f}',
                    ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color=color)

        ax.set_xticks(x)
        ax.set_xticklabels([TRACK_SHORT[t] for t in TRACKS])
        ax.set_xlabel('Track')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='upper right', fontsize=9, framealpha=0.95)

    axes[0].set_ylabel('Mean progress over 5 episodes (%)')
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(0, 105)
    fig.suptitle('Effect of fine-tuning vs. the unmodified time-trial agent\n'
                 '(green/red = Δ mean progress in percentage points; positive = adaptation helped)',
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    _save(fig, out_path)


def main():
    PLOTS_DIR.mkdir(exist_ok=True)
    plot_evaluation_matrix(PLOTS_DIR / 'evaluation_matrix.png')
    plot_adaptation_lift(PLOTS_DIR / 'adaptation_lift.png')
    if not RUNS_DIR.is_dir():
        print(f'{RUNS_DIR}/ not found: skipping the three training-curve figures.')
        return

    plot_training_grid(
        ['time_trial_wide', 'time_trial_track', 'time_trial_vegas'],
        ['reInvent2019_wide  (≈700k steps)',
         'reInvent2019_track  (≈200k steps)',
         'Vegas_track  (≈100k steps)'],
        'Time-Trial PPO training: per-track learning curves across the wide → track → Vegas curriculum',
        PLOTS_DIR / 'training_time_trial.png',
    )
    plot_training_grid(
        ['obstacle_avoidance', 'obstacle_avoidance_track', 'obstacle_avoidance_vegas'],
        ['reInvent2019_wide  (≈50k steps)',
         'reInvent2019_track  (≈25k steps)',
         'Vegas_track  (≈20k steps)'],
        'Object-Avoidance PPO fine-tuning from the time-trial agent (with 6 obstacles + OA reward)',
        PLOTS_DIR / 'training_object_avoidance.png',
    )
    plot_training_grid(
        ['head_to_bot', 'head_to_bot_track', 'head_to_bot_vegas'],
        ['reInvent2019_wide  (≈50k steps)',
         'reInvent2019_track  (≈25k steps)',
         'Vegas_track  (≈20k steps)'],
        'Head-to-Bot PPO fine-tuning from the time-trial agent (with 3 bot cars + H2B reward)',
        PLOTS_DIR / 'training_head_to_bot.png',
    )


if __name__ == '__main__':
    main()
