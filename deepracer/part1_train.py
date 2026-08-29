"""
Part I — Time-Trial training, evaluation, and demo.

Phases are independent so a crash in one doesn't waste hours of prior training.
Each phase restarts the sim on the right track via scripts/restart_deepracer.sh.

Usage:
    python part1_train.py --phase {train_wide|finetune_track|finetune_vegas|evaluate|demo|all}
"""

import argparse
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Optional

import torch
import yaml
from loguru import logger

from src.run import run
from src.utils import demo, evaluate, plot_metrics


MODELS_DIR = Path('models')
PLOTS_DIR = Path('plots')
DEMOS_DIR = Path('demos/time_trial')
EVAL_DIR = Path('evaluations/time_trial')
CHECKPOINTS_DIR = Path('checkpoints')
ENVIRONMENT_PARAMS_PATH = Path('configs/environment_params.yaml')
_CHECKPOINT_RE = re.compile(r'ppo_agent_step(\d+)\.pt$')


def _set_world_in_yaml(world_name: str) -> None:
    """The bash launcher only forwards -W as EVAL_WORLD_NAME into the container;
    src.utils.get_world_name re-reads the YAML, so we must update it here too."""
    with open(ENVIRONMENT_PARAMS_PATH, 'r') as f:
        params = yaml.safe_load(f)
    if params.get('WORLD_NAME') != world_name:
        params['WORLD_NAME'] = world_name
        with open(ENVIRONMENT_PARAMS_PATH, 'w') as f:
            yaml.safe_dump(params, f, default_flow_style=False)
        logger.info(
            f'Updated configs/environment_params.yaml: WORLD_NAME -> {world_name}'
        )


def _latest_checkpoint(experiment_name: str) -> Optional[Path]:
    """Highest-step checkpoint for this experiment, or None. Scoped per
    experiment so resuming finetune_track won't pick up a train_wide ckpt."""
    exp_dir = CHECKPOINTS_DIR / experiment_name
    if not exp_dir.is_dir():
        return None
    best: Optional[tuple] = None
    for path in exp_dir.glob('ppo_agent_step*.pt'):
        match = _CHECKPOINT_RE.search(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if best is None or step > best[0]:
            best = (step, path)
    return best[1] if best else None

TRACKS = ['reInvent2019_wide', 'reInvent2019_track', 'Vegas_track']


def restart_sim(world_name: str) -> None:
    _set_world_in_yaml(world_name)
    logger.info(f'Restarting sim on {world_name}')
    subprocess.run(
        ['bash', 'scripts/restart_deepracer.sh', '-W', world_name],
        check=True,
    )


def _resolve_pretrained(phase_label: str, experiment_name: str,
                        fallback: Optional[Path]) -> Optional[str]:
    """Prefer a crashed-run checkpoint for this experiment; otherwise the
    previous phase's final model."""
    resume = _latest_checkpoint(experiment_name)
    if resume is not None:
        logger.info(f'Resuming {phase_label} from checkpoint {resume}')
        return str(resume)
    if fallback is not None and fallback.exists():
        logger.info(f'Starting {phase_label} from prior phase model {fallback}')
        return str(fallback)
    logger.info(f'Starting {phase_label} from scratch (no checkpoint or prior model)')
    return None


def phase_train_wide(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    restart_sim('reInvent2019_wide')

    pretrained = _resolve_pretrained(
        phase_label='train_wide',
        experiment_name='time_trial_wide',
        fallback=None,
    )

    agent = run(
        {
            'experiment_name': 'time_trial_wide',
            'total_timesteps': args.steps_wide,
        },
        pretrained_path=pretrained,
    )
    out = MODELS_DIR / 'ppo_agent_wide.pt'
    torch.save(agent, out)
    logger.info(f'Saved → {out}')


def phase_finetune_track(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    restart_sim('reInvent2019_track')

    pretrained = _resolve_pretrained(
        phase_label='finetune_track',
        experiment_name='time_trial_track',
        fallback=MODELS_DIR / 'ppo_agent_wide.pt',
    )

    agent = run(
        {
            'experiment_name': 'time_trial_track',
            'total_timesteps': args.steps_finetune,
            'learning_rate': args.finetune_lr,
        },
        pretrained_path=pretrained,
    )
    out = MODELS_DIR / 'ppo_agent_track.pt'
    torch.save(agent, out)
    logger.info(f'Saved → {out}')


def phase_finetune_vegas(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    restart_sim('Vegas_track')

    pretrained = _resolve_pretrained(
        phase_label='finetune_vegas',
        experiment_name='time_trial_vegas',
        fallback=MODELS_DIR / 'ppo_agent_track.pt',
    )

    agent = run(
        {
            'experiment_name': 'time_trial_vegas',
            'total_timesteps': args.steps_finetune,
            'learning_rate': args.finetune_lr,
        },
        pretrained_path=pretrained,
    )
    final = MODELS_DIR / 'ppo_agent_final.pt'
    torch.save(agent, final)
    logger.info(f'Final agent saved → {final}')


def phase_evaluate(args):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    agent = torch.load(MODELS_DIR / 'ppo_agent_final.pt', weights_only=False)
    metrics = evaluate(agent, directory=str(EVAL_DIR))
    logger.info(f'Evaluation metrics: {metrics}')
    plot_metrics(metrics, title='Time-Trial Evaluation', directory=str(PLOTS_DIR))


def phase_demo(args):
    DEMOS_DIR.mkdir(parents=True, exist_ok=True)
    agent = torch.load(MODELS_DIR / 'ppo_agent_final.pt', weights_only=False)

    if args.demo_all_tracks:
        for track in TRACKS:
            logger.info(f'Demo on track: {track}')
            restart_sim(track)
            demo(agent, directory=str(DEMOS_DIR))
        logger.info(f'Demo videos saved in {DEMOS_DIR} (one subfolder per track)')
    else:
        restart_sim(args.demo_track)
        demo(agent, directory=str(DEMOS_DIR))
        logger.info(f'Demo video saved in {DEMOS_DIR}/{args.demo_track}')


PHASES = {
    'train_wide':     phase_train_wide,
    'finetune_track': phase_finetune_track,
    'finetune_vegas': phase_finetune_vegas,
    'evaluate':       phase_evaluate,
    'demo':           phase_demo,
}


def main():
    parser = argparse.ArgumentParser(description='Part I Time-Trial pipeline')
    parser.add_argument(
        '--phase',
        choices=list(PHASES.keys()) + ['all'],
        required=True,
        help='Which phase to run',
    )
    parser.add_argument('--steps-wide',     type=int, default=2_000_000,
                        help='Steps for initial training on reInvent2019_wide')
    parser.add_argument('--steps-finetune', type=int, default=1_000_000,
                        help='Steps per fine-tuning run')
    parser.add_argument('--finetune-lr',    type=float, default=1e-4,
                        help='Learning rate for fine-tuning')
    parser.add_argument('--demo-track',     default='reInvent2019_wide',
                        choices=TRACKS, help='Track to record the demo on')
    parser.add_argument('--demo-all-tracks', action='store_true',
                        help='Run demo on all 3 tracks instead of just one '
                             '(overrides --demo-track)')
    args = parser.parse_args()

    def _run_phase(name: str) -> None:
        logger.info(f'=== Phase: {name} ===')
        try:
            PHASES[name](args)
        except BaseException as exc:
            # BaseException catches KeyboardInterrupt/SystemExit too — never
            # fall through to the next phase with a half-broken sim.
            logger.error(f'Phase {name!r} failed: {exc}')
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            try:
                sys.exit(1)
            finally:
                os._exit(1)

    if args.phase == 'all':
        for name in ('train_wide', 'finetune_track', 'finetune_vegas',
                     'evaluate', 'demo'):
            _run_phase(name)
    else:
        _run_phase(args.phase)


if __name__ == '__main__':
    sys.exit(main())
