"""
PPO training loop for AWS DeepRacer.

Usage (from repo root, with deepracer conda env active):
    python -m src.run                          # uses configs/hyper_params.yaml defaults
    python -m src.run --experiment time_trial  # explicit experiment name

TensorBoard:
    tensorboard --logdir runs/
"""

import time
import yaml
import torch
import torch.nn as nn
import datetime
import argparse
import subprocess
import numpy as np
import zmq
from loguru import logger
from munch import munchify
from torch.utils.tensorboard import SummaryWriter

from src.agents import PPOAgent
from src.transforms import FrameStack
from src.utils import device, set_seed, make_environment, lap_time

DEVICE = device()
HYPER_PARAMS_PATH: str = 'configs/hyper_params.yaml'
ENV_PARAMS_PATH: str = 'configs/environment_params.yaml'


def _current_world_name() -> str:
    with open(ENV_PARAMS_PATH, 'r') as f:
        return yaml.safe_load(f).get('WORLD_NAME', 'reInvent2019_wide')


def _recover_sim(old_env, environment_name: str):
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
    env = make_environment(environment_name)
    obs, info = env.reset()
    return env, obs, info


def tensor(x, dtype=torch.float, dev=DEVICE):
    return torch.tensor(x, dtype=dtype, device=dev)


def run(hparams: dict = {}, pretrained_path: str = None):
    with open(HYPER_PARAMS_PATH, 'r') as f:
        default_hparams = yaml.safe_load(f)
    final_hparams = default_hparams.copy()
    final_hparams.update(hparams)
    args = munchify(final_hparams)

    run_name = (
        f"{args.environment}__{args.experiment_name}"
        f"__{args.seed}__{int(time.time())}"
    )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        'hyperparameters',
        "|param|value|\n|-|-|\n"
        + "\n".join([f"|{k}|{v}|" for k, v in vars(args).items()])
    )

    set_seed(args.seed)

    env = make_environment(args.environment)
    frame_stack = FrameStack()
    obs_dim = frame_stack.stacked_dim
    n_actions = env.action_space.n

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

    global_step  = 0
    start_time   = time.time()
    num_updates  = total_timesteps // num_steps

    try:
        observation, info = env.reset()
    except zmq.error.Again:
        logger.warning(
            'zmq.error.Again on initial env.reset(); '
            'waiting 5s, restarting sim, retrying reset.'
        )
        time.sleep(5)
        env, observation, info = _recover_sim(env, args.environment)
    next_obs  = tensor(frame_stack.reset(observation))
    next_done = tensor(0.0)

    best_progress = 0.0

    for update in range(1, num_updates + 1):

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
                env, obs_np, info = _recover_sim(env, args.environment)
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

                best_progress = max(best_progress, ep_prog)
                try:
                    observation, info = env.reset()
                except zmq.error.Again:
                    logger.warning(
                        f'zmq.error.Again on env.reset() at step={global_step}; '
                        f'waiting 5s, restarting sim, retrying reset.'
                    )
                    time.sleep(5)
                    env, observation, info = _recover_sim(env, args.environment)
                next_obs  = tensor(frame_stack.reset(observation))
                next_done = tensor(0.0)

        with torch.no_grad():
            next_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
            advantages = torch.zeros_like(rew_buf)
            last_gae   = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    next_val = next_value
                else:
                    next_non_terminal = 1.0 - done_buf[t + 1]
                    next_val = val_buf[t + 1]
                delta      = (
                    rew_buf[t]
                    + gamma * next_val * next_non_terminal
                    - val_buf[t]
                )
                last_gae   = delta + gamma * gae_lambda * next_non_terminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        b_obs        = obs_buf.reshape(-1, obs_dim)
        b_actions    = act_buf.reshape(-1)
        b_logprobs   = logp_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns    = returns.reshape(-1)
        b_values     = val_buf.reshape(-1)

        b_advantages = (
            (b_advantages - b_advantages.mean())
            / (b_advantages.std() + 1e-8)
        )

        clip_fracs = []
        for epoch in range(num_epochs):
            indices = torch.randperm(num_steps, device=DEVICE)
            for start in range(0, num_steps, minibatch_size):
                mb_idx = indices[start: start + minibatch_size]

                _, new_logp, entropy, new_value = agent.get_action_and_value(
                    b_obs[mb_idx], b_actions[mb_idx]
                )
                log_ratio  = new_logp - b_logprobs[mb_idx]
                ratio      = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fracs.append(
                        ((ratio - 1.0).abs() > clip_coef).float().mean().item()
                    )

                mb_adv = b_advantages[mb_idx]

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                new_value = new_value.squeeze()
                v_loss_unclipped = (new_value - b_returns[mb_idx]) ** 2
                v_clipped = b_values[mb_idx] + torch.clamp(
                    new_value - b_values[mb_idx], -clip_coef, clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

        writer.add_scalar('losses/policy_loss',   pg_loss.item(),      global_step)
        writer.add_scalar('losses/value_loss',    v_loss.item(),       global_step)
        writer.add_scalar('losses/entropy',       entropy_loss.item(), global_step)
        writer.add_scalar('losses/total_loss',    loss.item(),         global_step)
        writer.add_scalar('losses/approx_kl',     approx_kl.item(),    global_step)
        writer.add_scalar('losses/clip_frac',     np.mean(clip_fracs), global_step)
        writer.add_scalar('charts/learning_rate',
                          optimizer.param_groups[0]['lr'],             global_step)

        sps = int(global_step / (time.time() - start_time))
        writer.add_scalar('charts/SPS', sps, global_step)

        if update % args.save_every == 0 or update == num_updates:
            ckpt_dir = f'checkpoints/{args.experiment_name}'
            import os; os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = f'{ckpt_dir}/{agent.name}_step{global_step}.pt'
            torch.save(agent.state_dict(), ckpt_path)
            logger.info(f'Checkpoint saved → {ckpt_path}')

    import os; os.makedirs('models', exist_ok=True)
    final_path = f'models/{agent.name}.pt'
    torch.save(agent, final_path)
    logger.info(f'Final model saved → {final_path}')

    env.close()
    writer.close()
    return agent


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default=None)
    parser.add_argument('--lr',         type=float, default=None)
    parser.add_argument('--steps',      type=int,   default=None)
    parser.add_argument('--pretrained', type=str,   default=None,
                        help='Path to a saved agent (.pt) to warm-start from')
    cli = parser.parse_args()

    overrides = {}
    if cli.experiment: overrides['experiment_name'] = cli.experiment
    if cli.lr:         overrides['learning_rate']   = cli.lr
    if cli.steps:      overrides['total_timesteps'] = cli.steps

    run(overrides, pretrained_path=cli.pretrained)