"""
Object-avoidance and head-to-bot fine-tuning, evaluation, and demo.

Fine-tunes from the time-trial agent (models/ppo_agent_final.pt).
For each race type: configures the env, swaps in the task-specific reward
file, evaluates the time-trial baseline, fine-tunes through a wide → track →
Vegas curriculum, evaluates the adapted agent, and records a demo.

Usage:
    python finetune_race_types.py --phase {baseline_oa|train_oa|finetune_oa_track|
                                   finetune_oa_vegas|evaluate_oa|demo_oa|
                                   baseline_h2b|train_h2b|finetune_h2b_track|
                                   finetune_h2b_vegas|evaluate_h2b|demo_h2b|
                                   restore|all}
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from loguru import logger

from src.run import run
from src.utils import demo, evaluate, plot_metrics


CONFIGS_DIR = Path('configs')
ENV_PARAMS  = CONFIGS_DIR / 'environment_params.yaml'
REWARD_TT   = CONFIGS_DIR / 'reward_function.py'          # active reward used by sim
REWARD_OA   = CONFIGS_DIR / 'reward_function_oa.py'
REWARD_H2B  = CONFIGS_DIR / 'reward_function_h2b.py'
REWARD_BACKUP = CONFIGS_DIR / '.reward_function_tt_backup.py'

MODELS_DIR = Path('models')
PLOTS_DIR  = Path('plots')
TRACKS = ['reInvent2019_wide', 'reInvent2019_track', 'Vegas_track']


def restart_sim(world_name: str) -> None:
    logger.info(f'Restarting sim on {world_name}')
    subprocess.run(
        ['bash', 'scripts/restart_deepracer.sh', '-W', world_name],
        check=True,
    )


def set_env_params(obstacles: int, bot_cars: int, world: str) -> None:
    """Edit configs/environment_params.yaml in place."""
    with open(ENV_PARAMS, 'r') as f:
        params = yaml.safe_load(f)
    params['NUMBER_OF_OBSTACLES'] = str(obstacles)
    params['NUMBER_OF_BOT_CARS']  = str(bot_cars)
    params['WORLD_NAME']          = world
    with open(ENV_PARAMS, 'w') as f:
        yaml.dump(params, f, default_flow_style=False)
    logger.info(
        f'environment_params.yaml → obstacles={obstacles} '
        f'bots={bot_cars} world={world}'
    )


def swap_reward(source: Path) -> None:
    """
    Copy a task-specific reward file into configs/reward_function.py so the
    sim picks it up on the next restart. Preserves the Time-Trial reward
    under configs/.reward_function_tt_backup.py on first use.
    """
    if not REWARD_BACKUP.exists():
        shutil.copy(REWARD_TT, REWARD_BACKUP)
        logger.info(f'Backed up Time-Trial reward → {REWARD_BACKUP}')
    shutil.copy(source, REWARD_TT)
    logger.info(f'Active reward ← {source.name}')


def restore_reward() -> None:
    if REWARD_BACKUP.exists():
        shutil.copy(REWARD_BACKUP, REWARD_TT)
        logger.info('Restored Time-Trial reward')
    else:
        logger.warning('No Time-Trial reward backup found; skipping restore')


# ---------------------------------------------------------------- #
# Object-Avoidance phases
# ---------------------------------------------------------------- #
def phase_baseline_oa(args):
    """Evaluate the unmodified time-trial agent on the OA task."""
    out_dir = Path('evaluations/baseline_oa')
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    set_env_params(obstacles=6, bot_cars=0, world=args.demo_track)
    # baseline uses the Time-Trial reward (no swap)
    restart_sim(args.demo_track)

    agent = torch.load(MODELS_DIR / 'ppo_agent_final.pt', weights_only=False)
    metrics = evaluate(agent, directory=str(out_dir))
    plot_metrics(metrics, title='OA Baseline (Time-Trial agent)',
                 directory=str(PLOTS_DIR))


def phase_train_oa(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    set_env_params(obstacles=6, bot_cars=0, world=args.demo_track)
    swap_reward(REWARD_OA)
    restart_sim(args.demo_track)

    agent = run(
        {
            'experiment_name': 'obstacle_avoidance',
            'total_timesteps': args.steps_finetune,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,   # slightly higher exploration around obstacles
        },
        pretrained_path=str(MODELS_DIR / 'ppo_agent_final.pt'),
    )
    # Canonical name is loaded by downstream phases; stage snapshot is kept
    # for report comparisons.
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa_wide.pt')
    logger.info(f'Saved → ppo_agent_oa.pt + ppo_agent_oa_wide.pt')


def phase_finetune_oa_track(args):
    """Curriculum finetune: load ppo_agent_oa.pt (wide-trained) and adapt to
    reInvent2019_track with obstacles."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    track = 'reInvent2019_track'
    set_env_params(obstacles=6, bot_cars=0, world=track)
    swap_reward(REWARD_OA)
    restart_sim(track)

    pretrained = MODELS_DIR / 'ppo_agent_oa.pt'
    if not pretrained.exists():
        raise FileNotFoundError(
            f'{pretrained} missing — run phase train_oa first.'
        )

    agent = run(
        {
            'experiment_name': 'obstacle_avoidance_track',
            'total_timesteps': args.steps_finetune_track,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,
        },
        pretrained_path=str(pretrained),
    )
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa_track.pt')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_oa.pt"} (track-finetuned)')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_oa_track.pt"} (stage snapshot)')


def phase_finetune_oa_vegas(args):
    """Curriculum finetune: load ppo_agent_oa.pt (track-finetuned) and adapt
    to Vegas_track with obstacles."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    track = 'Vegas_track'
    set_env_params(obstacles=6, bot_cars=0, world=track)
    swap_reward(REWARD_OA)
    restart_sim(track)

    pretrained = MODELS_DIR / 'ppo_agent_oa.pt'
    if not pretrained.exists():
        raise FileNotFoundError(
            f'{pretrained} missing — run phase finetune_oa_track first.'
        )

    agent = run(
        {
            'experiment_name': 'obstacle_avoidance_vegas',
            'total_timesteps': args.steps_finetune_vegas,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,
        },
        pretrained_path=str(pretrained),
    )
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_oa_vegas.pt')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_oa.pt"} (vegas-finetuned)')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_oa_vegas.pt"} (stage snapshot)')


def phase_evaluate_oa(args):
    out_dir = Path('evaluations/oa')
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    set_env_params(obstacles=6, bot_cars=0, world=args.demo_track)
    swap_reward(REWARD_OA)

    agent = torch.load(MODELS_DIR / 'ppo_agent_oa.pt', weights_only=False)
    metrics = evaluate(agent, directory=str(out_dir))
    plot_metrics(metrics, title='Object-Avoidance Evaluation',
                 directory=str(PLOTS_DIR))


def phase_demo_oa(args):
    out_dir = Path('demos/obstacle_avoidance')
    out_dir.mkdir(parents=True, exist_ok=True)
    set_env_params(obstacles=6, bot_cars=0, world=args.demo_track)
    swap_reward(REWARD_OA)
    restart_sim(args.demo_track)

    agent = torch.load(MODELS_DIR / 'ppo_agent_oa.pt', weights_only=False)
    demo(agent, directory=str(out_dir))


# ---------------------------------------------------------------- #
# Head-to-Bot phases
# ---------------------------------------------------------------- #
def phase_baseline_h2b(args):
    out_dir = Path('evaluations/baseline_h2b')
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    set_env_params(obstacles=0, bot_cars=3, world=args.demo_track)
    restart_sim(args.demo_track)

    agent = torch.load(MODELS_DIR / 'ppo_agent_final.pt', weights_only=False)
    metrics = evaluate(agent, directory=str(out_dir))
    plot_metrics(metrics, title='H2B Baseline (Time-Trial agent)',
                 directory=str(PLOTS_DIR))


def phase_train_h2b(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    set_env_params(obstacles=0, bot_cars=3, world=args.demo_track)
    swap_reward(REWARD_H2B)
    restart_sim(args.demo_track)

    agent = run(
        {
            'experiment_name': 'head_to_bot',
            'total_timesteps': args.steps_finetune,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,
        },
        pretrained_path=str(MODELS_DIR / 'ppo_agent_final.pt'),
    )
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b_wide.pt')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b.pt"}')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b_wide.pt"} (stage snapshot)')


def phase_finetune_h2b_track(args):
    """Curriculum finetune: load ppo_agent_h2b.pt (wide-trained) and adapt
    to reInvent2019_track with bot cars."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    track = 'reInvent2019_track'
    set_env_params(obstacles=0, bot_cars=3, world=track)
    swap_reward(REWARD_H2B)
    restart_sim(track)

    pretrained = MODELS_DIR / 'ppo_agent_h2b.pt'
    if not pretrained.exists():
        raise FileNotFoundError(
            f'{pretrained} missing — run phase train_h2b first.'
        )

    agent = run(
        {
            'experiment_name': 'head_to_bot_track',
            'total_timesteps': args.steps_finetune_track,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,
        },
        pretrained_path=str(pretrained),
    )
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b_track.pt')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b.pt"} (track-finetuned)')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b_track.pt"} (stage snapshot)')


def phase_finetune_h2b_vegas(args):
    """Curriculum finetune: load ppo_agent_h2b.pt (track-finetuned) and adapt
    to Vegas_track with bot cars."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    track = 'Vegas_track'
    set_env_params(obstacles=0, bot_cars=3, world=track)
    swap_reward(REWARD_H2B)
    restart_sim(track)

    pretrained = MODELS_DIR / 'ppo_agent_h2b.pt'
    if not pretrained.exists():
        raise FileNotFoundError(
            f'{pretrained} missing — run phase finetune_h2b_track first.'
        )

    agent = run(
        {
            'experiment_name': 'head_to_bot_vegas',
            'total_timesteps': args.steps_finetune_vegas,
            'learning_rate': args.finetune_lr,
            'ent_coef': 0.02,
        },
        pretrained_path=str(pretrained),
    )
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b.pt')
    torch.save(agent, MODELS_DIR / 'ppo_agent_h2b_vegas.pt')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b.pt"} (vegas-finetuned)')
    logger.info(f'Saved → {MODELS_DIR / "ppo_agent_h2b_vegas.pt"} (stage snapshot)')


def phase_evaluate_h2b(args):
    out_dir = Path('evaluations/h2b')
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    set_env_params(obstacles=0, bot_cars=3, world=args.demo_track)
    swap_reward(REWARD_H2B)

    agent = torch.load(MODELS_DIR / 'ppo_agent_h2b.pt', weights_only=False)
    metrics = evaluate(agent, directory=str(out_dir))
    plot_metrics(metrics, title='Head-to-Bot Evaluation',
                 directory=str(PLOTS_DIR))


def phase_demo_h2b(args):
    out_dir = Path('demos/head_to_bot')
    out_dir.mkdir(parents=True, exist_ok=True)
    set_env_params(obstacles=0, bot_cars=3, world=args.demo_track)
    swap_reward(REWARD_H2B)
    restart_sim(args.demo_track)

    agent = torch.load(MODELS_DIR / 'ppo_agent_h2b.pt', weights_only=False)
    demo(agent, directory=str(out_dir))


def phase_restore(args):
    """Restore the Time-Trial reward after the fine-tuning experiments."""
    restore_reward()


PHASES = {
    'baseline_oa':         phase_baseline_oa,
    'train_oa':            phase_train_oa,
    'finetune_oa_track':   phase_finetune_oa_track,
    'finetune_oa_vegas':   phase_finetune_oa_vegas,
    'evaluate_oa':         phase_evaluate_oa,
    'demo_oa':             phase_demo_oa,
    'baseline_h2b':        phase_baseline_h2b,
    'train_h2b':           phase_train_h2b,
    'finetune_h2b_track':  phase_finetune_h2b_track,
    'finetune_h2b_vegas':  phase_finetune_h2b_vegas,
    'evaluate_h2b':        phase_evaluate_h2b,
    'demo_h2b':            phase_demo_h2b,
    'restore':             phase_restore,
}


def main():
    parser = argparse.ArgumentParser(description='Object-avoidance and head-to-bot pipeline')
    parser.add_argument(
        '--phase',
        choices=list(PHASES.keys()) + ['all'],
        required=True,
    )
    parser.add_argument('--steps-finetune', type=int, default=1_000_000,
                        help='Steps for the wide-track fine-tune phase '
                             '(train_oa, train_h2b)')
    parser.add_argument('--steps-finetune-track', type=int, default=25_000,
                        help='Steps for the reInvent2019_track curriculum '
                             'finetune phase (finetune_oa_track, '
                             'finetune_h2b_track)')
    parser.add_argument('--steps-finetune-vegas', type=int, default=20_000,
                        help='Steps for the Vegas_track curriculum finetune '
                             'phase (finetune_oa_vegas, finetune_h2b_vegas)')
    parser.add_argument('--finetune-lr', type=float, default=1e-4,
                        help='Learning rate for fine-tuning')
    parser.add_argument('--demo-track', default='reInvent2019_wide',
                        choices=TRACKS,
                        help='Track used for baseline / eval / demo phases '
                             '(NOT for finetune_*_track or _vegas, which '
                             'use their own track).')
    args = parser.parse_args()

    if args.phase == 'all':
        # Curriculum order: train wide → finetune track → finetune vegas →
        # eval (all 3 tracks) → demo. Same pattern for both OA and H2B.
        for name in (
            'baseline_oa',
            'train_oa', 'finetune_oa_track', 'finetune_oa_vegas',
            'evaluate_oa', 'demo_oa',
            'baseline_h2b',
            'train_h2b', 'finetune_h2b_track', 'finetune_h2b_vegas',
            'evaluate_h2b', 'demo_h2b',
            'restore',
        ):
            logger.info(f'=== Phase: {name} ===')
            PHASES[name](args)
    else:
        PHASES[args.phase](args)


if __name__ == '__main__':
    sys.exit(main())
