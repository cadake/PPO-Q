"""Numerical and rollout checks. Run directly or with torchrun (see README)."""
import argparse
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import torch

from model.distributed import Runtime, training_runtime
from model.utils import TrainingLayout, gen_seeds, get_config_path, setup_training


def preset(name="CartPole"):
    return setup_training(get_config_path(name))


def flat(parameters):
    return torch.cat([p.detach().reshape(-1) for p in parameters])


class LayoutTests(unittest.TestCase):
    def test_device_masks(self):
        from model.distributed import _select_device

        with patch.dict(os.environ, PPOQ_DEVICE="cuda", CUDA_VISIBLE_DEVICES="5,7"):
            with patch("torch.cuda.device_count", return_value=1), patch("torch.cuda.set_device") as bind:
                self.assertEqual(_select_device(1, 2), torch.device("cuda:0"))
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "7")
                bind.assert_called_once_with(0)
        for devices in ("2,2", "0,1", "0,,1,3"):
            with patch.dict(os.environ, PPOQ_DEVICE="cuda", CUDA_VISIBLE_DEVICES=devices):
                with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                    _select_device(0, 4)
        with patch.dict(os.environ, PPOQ_DEVICE="cpu", CUDA_VISIBLE_DEVICES="5,7"):
            self.assertEqual(_select_device(1, 2), torch.device("cpu"))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5,7")

    def test_layout_and_seeds(self):
        for name, iterations in [("CartPole", 390), ("LunarLander(C)", 106)]:
            args = preset(name)
            for size in (1, 2, 4, 8):
                layout = TrainingLayout.from_args(args, size)
                self.assertEqual(layout.iterations, iterations)
                self.assertEqual(layout.num_envs * size, args.num_envs)
                self.assertEqual(layout.batch_size * size, args.batch_size)
                self.assertEqual(layout.mini_batch_size * size, args.mini_batch_size)
                seeds = [seed for r in range(size) for seed in gen_seeds(args, r, size)]
                self.assertEqual(seeds, list(range(args.seed, args.seed + args.num_envs)))

    def test_unsupported_layouts(self):
        for name in ("MountainCar(C)", "Pendulum", "Acrobot"):
            TrainingLayout.from_args(preset(name), 1)
            with self.assertRaises(ValueError):
                TrainingLayout.from_args(preset(name), 8)
        args = preset()
        for key, value in [("mini_batch_size", 17), ("n_steps", 0),
                           ("max_train_steps", 4), ("normalize_reward", True)]:
            with patch.object(args, key, value), self.assertRaises(ValueError):
                TrainingLayout.from_args(args, 2)


class ParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = training_runtime()
        cls.runtime = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)

    def test_gae_stops_at_episode_boundaries(self):
        from model.trainer import compute_gae

        # The second environment ends at t=0. The first one bootstraps at t=1.
        states = torch.zeros(2, 2, 4)
        actions = torch.zeros(2, 2, dtype=torch.long)
        zeros = torch.zeros(2, 2)
        rollout = (states, actions, zeros, torch.ones(2, 2), zeros,
                   torch.tensor([[0., 1.], [0., 0.]]), torch.tensor([2., 4.]))
        batch = compute_gae(rollout, gamma=0.5, lamda=1.)
        torch.testing.assert_close(batch.advantages.flatten(), torch.tensor([2., 1., 2., 3.]))
        torch.testing.assert_close(batch.targets, batch.advantages)

    def test_parameter_check_rejects_invalid_models(self):
        rt = self.runtime
        model = torch.nn.Linear(1, 1, bias=False, device=rt.device)
        with torch.no_grad():
            model.weight.fill_(float("nan") if rt.primary else 0)
        with self.assertRaises((RuntimeError, FloatingPointError)):
            rt.check_parameters(model)
        if rt.world_size > 1:
            with torch.no_grad():
                model.weight.fill_(float(rt.rank))
            with self.assertRaisesRegex(RuntimeError, "replicas differ"):
                rt.check_parameters(model)

    def test_collectives_and_ragged_episodes(self):
        rt = self.runtime
        ranks = rt.gather(torch.tensor([rt.rank], device=rt.device))
        self.assertEqual([int(x.item()) for x in ranks], list(range(rt.world_size)))
        events = [(2, 3., 4), (4, 5., 6)] if rt.primary else []
        self.assertEqual(rt.gather_episodes(events), [(2, 3., 4), (4, 5., 6)])
        self.assertEqual(rt.gather_episodes([]), [])

    def test_global_minibatch_coverage_and_stats(self):
        from model.trainer import Batch, minibatches

        rt = self.runtime
        args = preset()
        args.K_epochs = 2
        for size in (256, 64, 48):
            args.mini_batch_size = size
            layout = TrainingLayout.from_args(args, rt.world_size)
            ids = torch.arange(args.batch_size, device=rt.device).view(args.n_steps, args.num_envs)
            ids = ids.chunk(rt.world_size, dim=1)[rt.rank].reshape(-1, 1)
            adv = (ids.float() * 0.125).square()
            data = Batch(ids.float(), ids.flatten(), ids.float(), adv, adv)
            rng = torch.Generator().manual_seed(72)
            gen = minibatches(data, args, layout, rt, rng)
            expected = torch.Generator().manual_seed(72)
            for _ in range(args.K_epochs):
                seen = []
                for ref in torch.randperm(args.batch_size, generator=expected).split(size):
                    mini = next(gen)
                    global_ids = torch.cat(rt.gather(mini.actions))
                    values = torch.cat(rt.gather(mini.advantages))
                    seen.extend(global_ids.tolist())
                    if size < args.batch_size:
                        torch.testing.assert_close(global_ids.cpu(), ref)
                    target = (global_ids.float() * 0.125).square().view(-1, 1)
                    torch.testing.assert_close(values, (target - target.mean()) / (target.std() + 1e-8))
                    torch.testing.assert_close(mini.states.flatten(), mini.actions.float())
                self.assertEqual(sorted(seen), list(range(args.batch_size)))
            with self.assertRaises(StopIteration):
                next(gen)

    def test_actor_critic_ddp_matches_global_update(self):
        from model.trainer import Batch, PPO, standardize

        rt = self.runtime
        for name, states, actions in [("CartPole", 4, 2), ("LunarLander(C)", 8, 2)]:
            args = preset(name)
            args.state_dim, args.action_dim = states, actions
            torch.manual_seed(99 + rt.rank)  # DDP must broadcast rank zero's weights.
            parallel = PPO(args, rt)
            torch.manual_seed(99)
            reference = PPO(args, Runtime(rt.device))
            params = list(parallel.model.parameters())
            ref_params = list(reference.model.parameters())
            torch.testing.assert_close(flat(params), flat(ref_params), rtol=0, atol=0)
            n = 16 * rt.world_size
            obs = torch.randn(n, states).to(rt.device)
            act = torch.rand(n, actions).mul(.8).add(.1) if args.is_continuous else torch.arange(n) % 2
            act = act.to(rt.device)
            with torch.no_grad():
                dist = reference._distribution(reference.actor(obs))
                old = dist.log_prob(act).reshape(n, -1).sum(1, keepdim=True)
                old += torch.linspace(-.25, .25, n, device=rt.device).view(-1, 1)
            adv = standardize(torch.arange(n, device=rt.device).float().view(-1, 1))
            data = Batch(obs, act, old, adv, torch.randn(n, 1).to(rt.device))
            part = Batch(*(x.chunk(rt.world_size)[rt.rank] for x in data))
            ref_loss = reference.loss(data)
            local_loss = parallel.loss(part)
            mean_loss = torch.stack(rt.gather(local_loss.detach())).mean()
            torch.testing.assert_close(mean_loss, ref_loss.detach(), atol=2e-6, rtol=2e-5)
            ref_loss.backward()
            local_loss.backward()
            self.assertTrue(all(p.grad is not None for p in params))
            grads, baseline = flat(p.grad for p in params), flat(p.grad for p in ref_params)
            torch.testing.assert_close(grads, baseline, atol=2e-6, rtol=2e-5)
            reference.update(data)
            parallel.update(part)
            delta = (flat(params) - flat(ref_params)).abs().max().item()
            torch.testing.assert_close(flat(params), flat(ref_params), atol=1e-5, rtol=1e-5)
            for _ in range(2):
                parallel.update(part)
            local = flat(params)
            self.assertTrue(torch.isfinite(local).all())
            for copy in rt.gather(local):
                torch.testing.assert_close(local, copy, atol=0, rtol=0)
            if rt.primary:
                print(f"{name} world={rt.world_size} grad_max_abs={(grads-baseline).abs().max().item():.3g} "
                      f"one_step_max_abs={delta:.3g} replica_max_abs=0", flush=True)

    def test_truncated_rollout_and_save(self):
        from model.trainer import PPO, trainer

        rt = self.runtime
        args = preset()
        args.n_steps, args.K_epochs = 4, 2
        args.batch_size = args.n_steps * args.num_envs
        args.mini_batch_size, args.max_train_steps = 16, 2 * args.batch_size

        # Rank 0 alone bootstraps at steps 2 and 4. Calling DDP there would hang.
        def short_envs(args, seeds):
            limit = 2 if rt.primary else 100
            return gym.vector.SyncVectorEnv([
                lambda: gym.wrappers.RecordEpisodeStatistics(
                    gym.make(args.env_name, max_episode_steps=limit)
                ) for _ in seeds
            ])

        with tempfile.TemporaryDirectory() as tmp, patch("model.trainer.make_vector_env", short_envs):
            result = trainer(args, rt, output_dir=tmp)
            self.assertEqual(result["steps"], 64)
            self.assertEqual(result["updates"], 8)
            self.assertEqual(result["replica_max_abs_diff"], 0 if rt.world_size > 1 else None)
            saved = list(Path(tmp).glob("weights/*/PPO_actor.pt"))
            self.assertEqual(len(saved), int(rt.primary))
            self.assertEqual(len(list(Path(tmp).glob("runs/*/events*"))), int(rt.primary))
            if rt.primary:
                self.assertGreaterEqual(result["episodes"], 4 * args.num_envs // rt.world_size)
                agent = PPO(args, Runtime(rt.device))
                for module, key in [(agent.actor, "actor"), (agent.critic, "critic")]:
                    path = saved[0].with_name(f"PPO_{key}.pt")
                    module.load_state_dict(torch.load(path, map_location=rt.device, weights_only=True))
                    self.assertTrue(torch.isfinite(flat(module.parameters())).all())


def cpu_worker(rank, port):
    # The Windows torchrun launcher can require libuv even if the wheel lacks it.
    os.environ.update(PPOQ_DEVICE="cpu", RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    torch.set_num_threads(1)
    unittest.main(module=sys.modules[__name__], argv=[sys.argv[0]], verbosity=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-pair", action="store_true", help="Spawn two local CPU/Gloo ranks")
    if parser.parse_args().cpu_pair:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        torch.multiprocessing.spawn(cpu_worker, args=(port,), nprocs=2)
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
