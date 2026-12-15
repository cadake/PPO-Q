"""Profile the PPO training loop on one device or with torchrun, excluding warmup."""
import argparse
import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


class PhaseTimers:
    """Synchronized wall times for diagnostics, including device work."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)

    @contextmanager
    def measure(self, name):
        self.runtime.synchronize()
        start = time.perf_counter()
        yield
        self.runtime.synchronize()
        self.seconds[name] += time.perf_counter() - start
        self.calls[name] += 1

    def report(self):
        import torch

        report = {}
        for name, seconds in self.seconds.items():
            per_rank = self.runtime.gather(torch.tensor([seconds], device=self.runtime.device))
            report[name] = dict(calls_per_rank=self.calls[name],
                                seconds_by_rank=[part.item() for part in per_rank],
                                max_mean_ms=max(part.item() for part in per_rank) * 1000 / self.calls[name])
        return report


def allreduce_probe(runtime, args, repeats=50):
    """Independent latency probe. DDP communication overlaps with backward."""
    if runtime.world_size == 1:
        return None
    import torch
    import torch.distributed as dist
    from model.distributed import Runtime
    from model.trainer import PPO

    model = PPO(args, Runtime(runtime.device)).model
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buf = torch.zeros(count, device=runtime.device, dtype=torch.float32)
    for _ in range(5):
        dist.all_reduce(buf)
    runtime.synchronize()
    runtime.barrier()
    start = time.perf_counter()
    for _ in range(repeats):
        dist.all_reduce(buf)
    runtime.synchronize()
    elapsed = time.perf_counter() - start
    times = runtime.gather(torch.tensor([elapsed], device=runtime.device))
    return dict(repeats=repeats, bytes_per_rank=buf.numel() * buf.element_size(),
                max_mean_ms=max(t.item() for t in times) * 1000 / repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="CartPole")
    parser.add_argument("--warmup", type=int, default=1, help="Unmeasured iterations")
    parser.add_argument("--iterations", type=int, default=5, help="Measured iterations")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("bench_results"))
    cli = parser.parse_args()
    if cli.iterations < 1 or cli.warmup < 0:
        parser.error("Need positive iterations and nonnegative warmup")

    from model.distributed import training_runtime
    from model.utils import get_config_path, setup_training

    args = setup_training(get_config_path(cli.config))
    if cli.seed is not None:
        args.seed = cli.seed
    args.max_train_steps = (cli.iterations + cli.warmup) * args.batch_size
    with training_runtime() as runtime:
        import torch
        import torchquantum as tq
        from model.trainer import trainer

        timer = PhaseTimers(runtime)
        result = trainer(args, runtime, output_dir=cli.output_dir, measure=timer.measure,
                         warmup=cli.warmup)
        result.update(
            config=cli.config, torch_version=str(torch.__version__),
            hardware=torch.cuda.get_device_name(runtime.device) if runtime.device.type == "cuda" else "cpu",
            triton_config=vars(tq.get_triton_config()), measured_iterations=cli.iterations,
            measured_steps=cli.iterations * args.batch_size,
            phases=timer.report(), standalone_allreduce=allreduce_probe(runtime, args),
        )
        if runtime.primary:
            path = cli.output_dir / f"{cli.config}_w{runtime.world_size}_s{args.seed}_{time.time_ns()}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Benchmark saved to {path}\n{json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()
