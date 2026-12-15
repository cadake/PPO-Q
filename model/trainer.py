"""PPO training with local environment rollouts and optional synchronous DDP."""
import json
import logging
import time
from contextlib import ExitStack, nullcontext
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta, Categorical
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.distributed import training_runtime
from model.models import ActorCritic, ContinuousActor, Critic, DiscreteActor
from model.utils import TrainingLayout, gen_seeds, make_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Batch(NamedTuple):
    states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    targets: torch.Tensor


class PPO:
    def __init__(self, args, runtime):
        self.device = runtime.device
        self.is_continuous = args.is_continuous
        self.epsilon = args.epsilon
        self.entropy_coef = args.entropy_coef
        actor_type = ContinuousActor if self.is_continuous else DiscreteActor
        self.actor = actor_type(n_wires=args.n_wires, n_blocks=args.n_blocks,
                                input_dim=args.state_dim, output_dim=args.action_dim,
                                ini_method=args.ini_method).to(self.device)
        self.critic = Critic(args.state_dim, [64, 64], nn.Tanh).to(self.device)
        self.model = runtime.wrap(ActorCritic(self.actor, self.critic))
        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=args.lr_a, eps=1e-5)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), lr=args.lr_c, eps=1e-5)

    def _distribution(self, policy):
        return Beta(*policy) if self.is_continuous else Categorical(probs=policy)

    @torch.no_grad()
    def interact_with_env(self, state):
        # No DDP forward during sampling: ranks can truncate at different times.
        dist = self._distribution(self.actor(state))
        action = dist.sample()
        log_prob = dist.log_prob(action)
        if self.is_continuous:
            log_prob = log_prob.sum(1)
        return action, log_prob, self.critic(state).flatten()

    @torch.no_grad()
    def bootstrap(self, observation, *, single):
        state = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if single:
            # Match the original sampler's RNG stream in single-process training.
            return self.interact_with_env(state)[2]
        return self.critic(state).flatten()

    def loss(self, batch):
        policy, values = self.model(batch.states)
        dist = self._distribution(policy)
        log_prob, entropy = dist.log_prob(batch.actions), dist.entropy()
        if self.is_continuous:
            log_prob, entropy = log_prob.sum(1), entropy.sum(1)
        ratios = (log_prob.view(-1, 1) - batch.old_log_probs).exp()
        clipped = ratios.clamp(1 - self.epsilon, 1 + self.epsilon)
        actor_loss = -torch.minimum(ratios * batch.advantages, clipped * batch.advantages).mean()
        critic_loss = nn.functional.mse_loss(values, batch.targets)
        return actor_loss - self.entropy_coef * entropy.mean() + 0.5 * critic_loss

    def update(self, batch, measure=nullcontext):
        self.optimizer_actor.zero_grad()
        self.optimizer_critic.zero_grad()
        with measure("forward_loss"):
            loss = self.loss(batch)
        with measure("backward_including_ddp"):
            loss.backward()
        with measure("clip_adam"):
            # DDP has averaged gradients by this point. Keep the original two norms.
            nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.optimizer_actor.step()
            self.optimizer_critic.step()

    def decay(self, args, fraction):
        if args.lr_decay:
            for optim, initial in [(self.optimizer_actor, args.lr_a), (self.optimizer_critic, args.lr_c)]:
                for group in optim.param_groups:
                    group["lr"] = initial * fraction
        if args.clip_decay:
            self.epsilon = args.epsilon * fraction


def collect_rollout(agent, envs, state, args, layout, runtime):
    """Record complete time sequences for this rank's environments."""
    shape = (args.n_steps, layout.num_envs)
    device = runtime.device
    states = torch.empty(shape + envs.single_observation_space.shape, device=device)
    actions = torch.empty(shape + envs.single_action_space.shape, device=device,
                          dtype=torch.float32 if args.is_continuous else torch.long)
    log_probs, rewards, values, dones = (torch.empty(shape, device=device) for _ in range(4))
    episodes = []
    single = runtime.world_size == 1

    for step in range(args.n_steps):
        states[step].copy_(torch.as_tensor(state))
        action, log_prob, value = agent.interact_with_env(states[step])
        actions[step], log_probs[step], values[step] = action, log_prob, value
        env_action = action.cpu().numpy()
        if args.is_continuous:
            low, high = envs.action_space.low, envs.action_space.high
            env_action = low + env_action * (high - low)
        state, reward, terminated, truncated, info = envs.step(env_action)
        for entry in info.get("final_info", ()):
            if entry is not None and "episode" in entry:
                episode = entry["episode"]
                episodes.append((step + 1, float(episode["r"][0]), int(episode["l"][0])))

        for i in np.flatnonzero(truncated):
            final_obs = info["final_observation"][i]
            if final_obs is not None:
                reward[i] += args.gamma * agent.bootstrap(final_obs, single=single).item()

        rewards[step].copy_(torch.as_tensor(reward))
        dones[step].copy_(torch.as_tensor(terminated | truncated))

    last_value = agent.bootstrap(state, single=single)
    return (states, actions, log_probs, rewards, values, dones, last_value), state, episodes


def compute_gae(rollout, gamma, lamda):
    states, actions, log_probs, rewards, values, dones, next_value = rollout
    advantages = torch.empty_like(rewards)
    gae = torch.zeros_like(next_value)
    for t in reversed(range(len(rewards))):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * mask * next_value - values[t]
        gae = delta + gamma * lamda * gae * mask
        advantages[t] = gae
        next_value = values[t]
    return Batch(states.flatten(0, 1), actions.flatten(0, 1), log_probs.reshape(-1, 1),
                 advantages.reshape(-1, 1), (advantages + values).reshape(-1, 1))


def standardize(advantages):
    # Use the sample standard deviation (correction=1), as in the original PPO.
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def minibatches(batch, args, layout, runtime, generator):
    """Shuffle once per epoch and normalize over each *global* mini-batch."""
    world, rank = runtime.world_size, runtime.rank
    if world > 1 and args.mini_batch_size >= args.batch_size:
        # One global update per epoch (CartPole). Share only the scalar advantages
        # once per rollout; the update covers the same samples in every epoch.
        advantages = standardize(torch.cat(runtime.gather(batch.advantages)))
        batch = batch._replace(advantages=advantages.chunk(world)[rank])
        for _ in range(args.K_epochs):
            order = torch.randperm(layout.batch_size, generator=generator).to(runtime.device)
            yield Batch(*(field[order] for field in batch))
        return

    if world > 1:
        # Assemble small, detached Gym transitions once, never quantum states.
        # Restore [time, global_env] ordering so the shared permutation gives an
        # exact global shuffle, even when a mini-batch draws unevenly from ranks.
        def combine(field):
            by_time = field.unflatten(0, (args.n_steps, layout.num_envs))
            return torch.cat(runtime.gather(by_time), dim=1).flatten(0, 1)

        batch = Batch(*(combine(field) for field in batch))

    for _ in range(args.K_epochs):
        order = torch.randperm(args.batch_size, generator=generator).to(runtime.device)
        for idx in order.split(args.mini_batch_size):
            advantages = standardize(batch.advantages[idx])
            if world > 1:
                idx = idx.chunk(world)[rank]
                advantages = advantages.chunk(world)[rank]
            yield Batch(batch.states[idx], batch.actions[idx], batch.old_log_probs[idx],
                        advantages, batch.targets[idx])


def make_vector_env(args, seeds):
    # Spawn avoids inheriting accelerator/collective state via fork.
    envs = gym.vector.AsyncVectorEnv(
        [make_env(args, seed, args.is_continuous) for seed in seeds], context="spawn"
    )
    if args.normalize_state:
        envs = gym.wrappers.NormalizeObservation(envs)
        envs = gym.wrappers.TransformObservation(envs, lambda obs: np.clip(obs, -10, 10))
    if args.normalize_reward:
        envs = gym.wrappers.NormalizeReward(envs, gamma=args.gamma)
        envs = gym.wrappers.TransformReward(envs, lambda reward: np.clip(reward, -10, 10))
    return envs


def save_weights(agent, envs, folder, summary):
    folder.mkdir(parents=True, exist_ok=False)
    # Unwrapped state_dict keys stay compatible with eval_gif.py.
    torch.save(agent.actor.state_dict(), folder / "PPO_actor.pt")
    torch.save(agent.critic.state_dict(), folder / "PPO_critic.pt")
    while hasattr(envs, "env"):
        if "obs_rms" in vars(envs):
            stats = envs.obs_rms
            (folder / "PPO_norm_stats.txt").write_text(
                f"Mean: {stats.mean.tolist()}\nVariance: {stats.var.tolist()}\n", encoding="utf-8"
            )
            break
        envs = envs.env
    (folder / "training.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def trainer(args, runtime=None, *, output_dir=".", measure=nullcontext, warmup=0):
    if runtime is None:
        with training_runtime() as runtime:
            return trainer(args, runtime, output_dir=output_dir, measure=measure, warmup=warmup)
    layout = TrainingLayout.from_args(args, runtime.world_size)
    if not 0 <= warmup < layout.iterations:
        raise ValueError("warmup must leave at least one iteration to measure")
    device = runtime.device
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    seeds = gen_seeds(args, runtime.rank, runtime.world_size)
    run_name = f"env_{args.env_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    logger.info("rank=%s/%s device=%s env=%s env_seeds=%s local_batch=%s local_mini_batch=%s",
                runtime.rank, runtime.world_size, device, args.env_name, seeds,
                layout.batch_size, layout.mini_batch_size)
    with ExitStack() as stack:
        envs = make_vector_env(args, seeds)
        stack.callback(envs.close)
        writer = None
        if runtime.primary:
            writer = SummaryWriter(str(Path(output_dir) / "runs" / run_name))
            stack.callback(writer.close)
        args.state_dim = envs.single_observation_space.shape[0]
        args.action_dim = (envs.single_action_space.shape[0] if args.is_continuous
                           else envs.single_action_space.n)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        agent = PPO(args, runtime)
        generator = None
        if runtime.world_size > 1:
            # Shared permutation, independent policy sampling streams.
            generator = torch.Generator().manual_seed(args.seed)
            np.random.seed(args.seed + runtime.rank)
            torch.manual_seed(args.seed + runtime.rank)

        state, _ = envs.reset(seed=seeds)
        returns = []
        updates = 0
        for iteration in tqdm(range(layout.iterations), disable=not runtime.primary):
            if iteration == warmup:
                runtime.synchronize()
                runtime.barrier()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
            timer = measure if iteration >= warmup else nullcontext
            with timer("sampling"):
                rollout, state, episodes = collect_rollout(agent, envs, state, args, layout, runtime)
            with timer("gae"):
                batch = compute_gae(rollout, args.gamma, args.lamda)

            episodes = runtime.gather_episodes(episodes)
            if runtime.primary:
                for step, reward, length in episodes:
                    global_step = iteration * args.batch_size + step * args.num_envs
                    writer.add_scalar("charts/episodic_return", reward, global_step)
                    writer.add_scalar("charts/episodic_length", length, global_step)
                    returns.append(reward)

            with timer("ppo_update"):
                for mini in minibatches(batch, args, layout, runtime, generator):
                    agent.update(mini, timer)
                    updates += 1
            agent.decay(args, 1 - iteration / layout.iterations)

        runtime.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
        timings = runtime.gather(torch.tensor([elapsed, peak], device=device))
        elapsed = max(item[0].item() for item in timings)
        replica_error = runtime.check_parameters(agent.model)
        steps = layout.iterations * args.batch_size
        summary = dict(env=args.env_name, continuous=args.is_continuous, seed=args.seed,
                       device=str(device), world_size=runtime.world_size, steps=steps,
                       iterations=layout.iterations, updates=updates, batch_size=args.batch_size,
                       mini_batch_size=args.mini_batch_size, epochs=args.K_epochs,
                       num_envs=args.num_envs, n_steps=args.n_steps, local_batch_size=layout.batch_size,
                       replica_max_abs_diff=replica_error,
                       warmup=warmup, elapsed_s=elapsed, steps_per_s=(steps - warmup * args.batch_size) / elapsed,
                       peak_memory_mib=[item[1].item() for item in timings])
        if runtime.primary:
            summary.update(episodes=len(returns),
                           last20_avg_return=float(np.mean(returns[-20:])) if returns else None,
                           max_return=max(returns, default=None))
            folder = Path(output_dir) / "weights" / run_name
            save_weights(agent, envs, folder, summary)
            logger.info("Training finished | %s | saved to %s", summary, folder)
        return summary
