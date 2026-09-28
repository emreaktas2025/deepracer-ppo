"""
PPO training loop for AWS DeepRacer.

Usage (from repo root, with deepracer conda env active):
    python -m src.run                          # uses configs/hyper_params.yaml defaults
    python -m src.run --experiment time_trial  # explicit experiment name

TensorBoard:
    tensorboard --logdir runs/
"""

import os
import time
import yaml
import signal
import tempfile
import torch
import datetime
import argparse
import subprocess
import numpy as np
import zmq
from loguru import logger
from munch import munchify
from torch.utils.tensorboard import SummaryWriter

from src.agents import PPOAgent
from src.ppo_core import PPOConfig, compute_gae, ppo_update
from src.run_config import check_resume_compat, done_after_reset, select_reward, session_seed
from src.run_record import EpisodeLog, check_manifest_hash, record_progress, start_session
from src.transforms import FrameStack, NUM_FRAMES, STACK_MODE
from src.utils import device, set_seed, make_environment, lap_time

DEVICE = device()
HYPER_PARAMS_PATH: str = 'configs/hyper_params.yaml'
ENV_PARAMS_PATH: str = os.path.join(os.environ.get('DR_CONFIGS_DIR', 'configs'),
                                    'environment_params.yaml')


def _current_world_name() -> str:
    with open(ENV_PARAMS_PATH, 'r') as f:
        return yaml.safe_load(f).get('WORLD_NAME', 'reInvent2019_wide')


def _recover_sim(old_env, environment_name: str, env_kwargs: dict):
    """Restart the sim container and rebuild the gym env after a zmq timeout."""
    world_name = _current_world_name()
    logger.warning(
        f'Restarting deepracer sim on {world_name} to recover from zmq timeout.'
    )
    try:
        old_env.close()
    except Exception as close_exc:
        logger.warning(f'Ignoring error on old env.close(): {close_exc}')
    subprocess.run(
        ['bash', 'scripts/restart_deepracer.sh', '-W', world_name],
        check=True,
    )
    env = make_environment(environment_name, **env_kwargs)
    obs, info = env.reset()
    return env, obs, info


def _atomic_torch_save(obj, path: str) -> None:
    """torch.save to a same-directory temp file, fsync, then os.replace, so a
    SIGKILL mid-save (SLURM's grace window expiring) can never leave a
    truncated checkpoint that the next --resume would fail to load."""
    fd, tmp_name = tempfile.mkstemp(dir=os.path.dirname(path) or '.',
                                    prefix=os.path.basename(path) + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _set_aside_aborted_episodes(episodes_path: str) -> str:
    """Rename episodes.csv to episodes.csv.aborted-<UTC timestamp>, never
    overwriting an earlier set-aside file."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = f'{episodes_path}.aborted-{stamp}'
    n = 1
    while os.path.exists(target):
        target = f'{episodes_path}.aborted-{stamp}.{n}'
        n += 1
    os.rename(episodes_path, target)
    logger.warning(f'No full checkpoint: moved the aborted session\'s {episodes_path} → {target}')
    return target


def tensor(x, dtype=torch.float, dev=DEVICE):
    return torch.tensor(x, dtype=dtype, device=dev)


def run(hparams: dict = {}, pretrained_path: str = None, resume: bool = False,
        run_dir: str = None):
    with open(HYPER_PARAMS_PATH, 'r') as f:
        default_hparams = yaml.safe_load(f)
    final_hparams = default_hparams.copy()
    final_hparams.update(hparams)
    final_hparams.setdefault('reward', None)        # None = the package default (v2)
    final_hparams.setdefault('fix_dones', False)
    args = munchify(final_hparams)

    # run_dir (Revision 8): every output of this run under one directory, so
    # concurrent array tasks never share a path. Without it, legacy paths.
    if run_dir is not None:
        ckpt_dir = os.path.join(run_dir, 'checkpoints')
        tb_root = os.path.join(run_dir, 'tb')
        final_path = os.path.join(run_dir, 'final_model.pt')
    else:
        ckpt_dir = f'checkpoints/{args.experiment_name}'
        tb_root = 'runs'
        final_path = None
    full_ckpt_path = os.path.join(ckpt_dir, 'ppo_agent_full.pt')

    # Full-state resume: restores agent, optimizer, step counters, and the LR
    # anneal position, and appends to the original TensorBoard run directory,
    # so a multi-session run is one continuous experiment rather than a
    # warm-started restart with a silently reset schedule.
    resume_state = None
    if resume:
        if pretrained_path is not None:
            raise ValueError('--resume and --pretrained are mutually exclusive')
        if not os.path.exists(full_ckpt_path):
            raise FileNotFoundError(
                f'--resume: no full checkpoint at {full_ckpt_path}'
            )
        resume_state = torch.load(
            full_ckpt_path, map_location=DEVICE, weights_only=False
        )
        run_name = resume_state['run_name']
    else:
        run_name = (
            f"{args.environment}__{args.experiment_name}"
            f"__{args.seed}__{int(time.time())}"
        )
    writer = SummaryWriter(os.path.join(tb_root, run_name))
    writer.add_text(
        'hyperparameters',
        "|param|value|\n|-|-|\n"
        + "\n".join([f"|{k}|{v}|" for k, v in vars(args).items()])
    )

    # Re-seeding the identical seed on every resumed session would replay the
    # same sampling sequence; derive it from the resumed update index so
    # sessions are deterministic without repeating. Without run_dir this is
    # the legacy seed + offset; with it, a hash of (seed, offset), so
    # requeued seeds never share a stream (see session_seed).
    seed_offset = resume_state['update'] if resume_state is not None else 0
    set_seed(session_seed(args.seed, seed_offset, run_dir is not None))

    env_kwargs = {}
    if args.reward is not None:
        env_kwargs['reward_function'] = select_reward(args.reward)
    if os.environ.get('DR_GYM_PORT'):
        env_kwargs['port'] = int(os.environ['DR_GYM_PORT'])
    env = make_environment(args.environment, seed=int(args.seed), **env_kwargs)
    frame_stack = FrameStack()
    obs_dim = frame_stack.stacked_dim
    n_actions = env.action_space.n

    cell_config = {
        'obs_dim': obs_dim, 'total_timesteps': int(args.total_timesteps),
        'seed': int(args.seed), 'reward': args.reward, 'stack_mode': STACK_MODE,
        'num_frames': NUM_FRAMES, 'fix_dones': bool(args.fix_dones),
    }

    agent = PPOAgent(obs_dim=obs_dim, n_actions=n_actions).to(DEVICE)
    if pretrained_path is not None:
        loaded = torch.load(pretrained_path, map_location=DEVICE, weights_only=False)
        state_dict = loaded.state_dict() if hasattr(loaded, 'state_dict') else loaded
        try:
            agent.load_state_dict(state_dict)
            logger.info(f'Warm-started agent from {pretrained_path}')
        except RuntimeError as exc:
            # v2 frame-stacked encoder + 15-action head are shape-incompatible
            # with v1 checkpoints; fall back to scratch rather than crash.
            logger.warning(
                f'Pretrained checkpoint {pretrained_path} is incompatible '
                f'with the current model shape ({exc.__class__.__name__}); '
                f'starting from scratch instead.'
            )
    optimizer = torch.optim.Adam(
        agent.parameters(), lr=args.learning_rate, eps=1e-5
    )

    global_step  = 0
    start_update = 1
    if resume_state is not None:
        check_resume_compat(resume_state, cell_config)
        agent.load_state_dict(resume_state['agent'])
        optimizer.load_state_dict(resume_state['optimizer'])
        global_step  = resume_state['global_step']
        start_update = resume_state['update'] + 1
        logger.info(
            f'Resumed from {full_ckpt_path}: '
            f'update={start_update - 1} global_step={global_step}'
        )

    logger.info(
        f"obs_dim={obs_dim}  n_actions={n_actions}  device={DEVICE}"
    )

    num_steps      = int(args.num_steps)
    num_epochs     = int(args.num_epochs)
    minibatch_size = int(args.minibatch_size)
    total_timesteps= int(args.total_timesteps)
    gamma          = float(args.gamma)
    gae_lambda     = float(args.gae_lambda)
    clip_coef      = float(args.clip_coef)
    ent_coef       = float(args.ent_coef)
    vf_coef        = float(args.vf_coef)
    max_grad_norm  = float(args.max_grad_norm)

    obs_buf     = torch.zeros((num_steps, obs_dim),   device=DEVICE)
    act_buf     = torch.zeros(num_steps,              device=DEVICE, dtype=torch.long)
    logp_buf    = torch.zeros(num_steps,              device=DEVICE)
    rew_buf     = torch.zeros(num_steps,              device=DEVICE)
    done_buf    = torch.zeros(num_steps,              device=DEVICE)
    val_buf     = torch.zeros(num_steps,              device=DEVICE)

    start_time   = time.time()
    session_start_step = global_step   # SPS is measured per session, not per run
    num_updates  = total_timesteps // num_steps

    episode_log = None
    if run_dir is not None:
        manifest_config = dict(cell_config, **{k: args[k] for k in (
            'learning_rate', 'ent_coef', 'gamma', 'gae_lambda', 'clip_coef',
            'num_steps', 'num_epochs', 'minibatch_size', 'vf_coef',
            'max_grad_norm', 'anneal_lr')})
        # v2's 30% racing-line term reads WORLD_NAME in this process and falls
        # back to the centerline score when it is unset (C1). Recording it puts
        # it under the config hash, so a resume under a different value is
        # refused by start_session. Not a checkpoint/CELL_CONFIG_KEYS field.
        manifest_config['racing_line_world'] = os.environ.get('WORLD_NAME') or None
        episodes_path = os.path.join(run_dir, 'episodes.csv')
        if (resume_state is None and os.path.exists(episodes_path)
                and not os.path.exists(full_ckpt_path)):
            # A session that died before its first full checkpoint: run_cell.sh
            # retries without --resume, so set its episodes aside (never
            # delete them) and start fresh. start_session then appends to the
            # same manifest, whose config-hash refusal is checked first so a
            # refused retry leaves the run dir untouched.
            check_manifest_hash(os.path.join(run_dir, 'manifest.json'), manifest_config)
            _set_aside_aborted_episodes(episodes_path)
        episode_log = EpisodeLog(episodes_path,
                                 resume_from_step=global_step if resume_state is not None else None)
        start_session(os.path.join(run_dir, 'manifest.json'), manifest_config,
                      start_step=global_step)

    try:
        observation, info = env.reset()
    except zmq.error.Again:
        logger.warning(
            'zmq.error.Again on initial env.reset(); '
            'waiting 5s, restarting sim, retrying reset.'
        )
        time.sleep(5)
        env, observation, info = _recover_sim(env, args.environment, env_kwargs)
    next_obs  = tensor(frame_stack.reset(observation))
    next_done = tensor(0.0)

    best_progress = 0.0

    # Graceful interrupt: the first Ctrl+C finishes the current update, saves
    # the full-state checkpoint, and exits cleanly (continue later with
    # --resume); a second Ctrl+C force-quits.
    stop_requested = {'flag': False}

    def _on_sigint(signum, frame):
        if stop_requested['flag']:
            raise KeyboardInterrupt
        stop_requested['flag'] = True
        logger.warning(
            f'Stop signal ({signum}) — finishing current update, then saving '
            f'full checkpoint and stopping. Ctrl+C again to force-quit.'
        )

    prev_int  = signal.getsignal(signal.SIGINT)
    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    signal.signal(signal.SIGINT, _on_sigint)
    signal.signal(signal.SIGUSR1, _on_sigint)

    def _save_full_checkpoint():
        os.makedirs(ckpt_dir, exist_ok=True)
        _atomic_torch_save({
            'format': 'full_v1',
            'agent': agent.state_dict(),
            'optimizer': optimizer.state_dict(),
            'global_step': global_step,
            'update': update,
            'run_name': run_name,
            'obs_dim': obs_dim,
            'total_timesteps': total_timesteps,
            'seed': int(args.seed),
            'experiment_name': args.experiment_name,
            **{k: cell_config[k] for k in ('reward', 'stack_mode', 'num_frames', 'fix_dones')},
        }, full_ckpt_path)
        logger.info(f'Full checkpoint saved → {full_ckpt_path}')

    update = start_update - 1   # defined for the helper if the loop never runs

    try:
        for update in range(start_update, num_updates + 1):

            if args.anneal_lr:
                frac = 1.0 - (update - 1.0) / num_updates
                optimizer.param_groups[0]['lr'] = frac * args.learning_rate

            for step in range(num_steps):
                global_step += 1
                obs_buf[step]  = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(
                        next_obs.unsqueeze(0)
                    )
                act_buf[step]  = action
                logp_buf[step] = logp
                val_buf[step]  = value.squeeze()

                zmq_recovered = False
                try:
                    obs_np, reward, terminated, truncated, info = env.step(
                        action.item()
                    )
                except zmq.error.Again:
                    logger.warning(
                        f'zmq.error.Again at step={global_step}; '
                        f'waiting 5s and restarting sim.'
                    )
                    time.sleep(5)
                    env, obs_np, info = _recover_sim(env, args.environment, env_kwargs)
                    reward = 0.0
                    terminated = False
                    truncated = False
                    zmq_recovered = True
                rew_buf[step] = tensor(reward)
                if zmq_recovered:
                    next_obs = tensor(frame_stack.reset(obs_np))
                else:
                    next_obs = tensor(frame_stack.step(obs_np))
                next_done = tensor(1.0 if zmq_recovered else float(terminated or truncated))

                if not zmq_recovered and (terminated or truncated):
                    ep_ret    = info['episode']['r']
                    ep_len    = info['episode']['l']
                    ep_prog   = info['reward_params']['progress']
                    ep_lap    = lap_time(info)
                    elapsed   = str(datetime.timedelta(
                        seconds=round(time.time() - start_time)
                    ))

                    logger.info(
                        f"update={update}  step={global_step}"
                        f"  return={ep_ret:.1f}  progress={ep_prog:.1f}%"
                        f"  lap={ep_lap}  elapsed={elapsed}"
                    )

                    writer.add_scalar('charts/episodic_return',   ep_ret,  global_step)
                    writer.add_scalar('charts/episodic_length',   ep_len,  global_step)
                    writer.add_scalar('charts/progress',          ep_prog, global_step)
                    if not np.isnan(ep_lap):
                        writer.add_scalar('charts/lap_time',      ep_lap,  global_step)

                    if episode_log is not None:
                        episode_log.append(
                            global_step=global_step, update=update, length=int(ep_len),
                            ret=float(ep_ret), progress=float(ep_prog),
                            terminated=bool(terminated), truncated=bool(truncated),
                            is_offtrack=bool(info['reward_params'].get('is_offtrack', False)),
                        )

                    best_progress = max(best_progress, ep_prog)
                    try:
                        observation, info = env.reset()
                    except zmq.error.Again:
                        logger.warning(
                            f'zmq.error.Again on env.reset() at step={global_step}; '
                            f'waiting 5s, restarting sim, retrying reset.'
                        )
                        time.sleep(5)
                        env, observation, info = _recover_sim(env, args.environment, env_kwargs)
                    next_obs  = tensor(frame_stack.reset(observation))
                    next_done = tensor(done_after_reset(bool(args.fix_dones)))

            with torch.no_grad():
                last_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
            advantages, returns = compute_gae(
                rewards=rew_buf, values=val_buf, dones=done_buf,
                last_value=last_value, last_done=next_done,
                gamma=gamma, gae_lambda=gae_lambda,
            )
            stats = ppo_update(
                agent, optimizer,
                batch={
                    'obs': obs_buf, 'actions': act_buf, 'logprobs': logp_buf,
                    'advantages': advantages, 'returns': returns, 'values': val_buf,
                },
                cfg=PPOConfig(
                    clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
                    max_grad_norm=max_grad_norm, num_epochs=num_epochs,
                    minibatch_size=minibatch_size,
                ),
            )
            for key, value in stats.items():
                writer.add_scalar(f'losses/{key}', value, global_step)
            writer.add_scalar('charts/learning_rate',
                              optimizer.param_groups[0]['lr'],             global_step)

            sps = int(
                (global_step - session_start_step)
                / max(time.time() - start_time, 1e-9)
            )
            writer.add_scalar('charts/SPS', sps, global_step)

            if update % args.save_every == 0 or update == num_updates:
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = f'{ckpt_dir}/{agent.name}_step{global_step}.pt'
                _atomic_torch_save(agent.state_dict(), ckpt_path)
                logger.info(f'Checkpoint saved → {ckpt_path}')
                _save_full_checkpoint()
                if run_dir is not None:
                    # completed means "every update ran" — a stop signal on the
                    # last update still finished all of them, so it must not
                    # freeze the manifest at completed=false (pace/run_cell.sh
                    # would requeue this cell forever).
                    record_progress(os.path.join(run_dir, 'manifest.json'), global_step, sps,
                                    completed=(update == num_updates))

            if stop_requested['flag']:
                _save_full_checkpoint()
                if run_dir is not None:
                    record_progress(os.path.join(run_dir, 'manifest.json'), global_step, sps,
                                    completed=(update == num_updates))
                logger.warning(
                    f'Stopped at update={update} global_step={global_step}. '
                    f'Resume with: python -m src.run --experiment '
                    f'{args.experiment_name} --steps {total_timesteps} --resume'
                )
                break

        if run_dir is not None and start_update > num_updates:
            # Resuming a cell whose every update already ran: the for loop
            # above is a no-op, so record_progress is never called from
            # inside it. Record completion here instead, or a manifest that
            # was left at completed=false by an earlier crash (or by a
            # SIGKILL landing before this fix) would requeue this cell
            # forever.
            record_progress(os.path.join(run_dir, 'manifest.json'), global_step, sps=0.0,
                            completed=True)

        # No post-loop full save needed: normal completion saves via the
        # update == num_updates branch, and a requested stop saves in its block.
        # Ruling: skip the final save only when run_dir is set and the loop was
        # stopped by a signal; without run_dir, keep legacy behaviour exactly
        # (a stopped run still saves models/{agent.name}.pt).
        if not (run_dir is not None and stop_requested['flag']):
            if final_path is not None:
                save_path = final_path
            else:
                os.makedirs('models', exist_ok=True)
                save_path = f'models/{agent.name}.pt'
            torch.save(agent, save_path)
            logger.info(f'Final model saved → {save_path}')

        if episode_log is not None:
            episode_log.close()

        env.close()
        writer.close()
        return agent
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGUSR1, prev_usr1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default=None)
    parser.add_argument('--lr',         type=float, default=None)
    parser.add_argument('--steps',      type=int,   default=None)
    parser.add_argument('--pretrained', type=str,   default=None,
                        help='Path to a saved agent (.pt) to warm-start from')
    parser.add_argument('--resume', action='store_true',
                        help='Continue this experiment from its full-state '
                             'checkpoint (optimizer, step count, and LR '
                             'schedule included)')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--reward', choices=['v1', 'v2'], default=None)
    parser.add_argument('--fix-dones', action='store_true',
                        help='cell F: keep done=1 on the first obs of a new episode (finding I3)')
    parser.add_argument('--run-dir', type=str, default=None)
    cli = parser.parse_args()

    overrides = {}
    if cli.experiment: overrides['experiment_name'] = cli.experiment
    if cli.lr:         overrides['learning_rate']   = cli.lr
    if cli.steps:      overrides['total_timesteps'] = cli.steps
    if cli.seed is not None: overrides['seed'] = cli.seed
    if cli.reward:           overrides['reward'] = cli.reward
    if cli.fix_dones:        overrides['fix_dones'] = True

    run(overrides, pretrained_path=cli.pretrained, resume=cli.resume, run_dir=cli.run_dir)