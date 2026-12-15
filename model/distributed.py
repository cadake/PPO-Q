"""Single-node torchrun lifecycle and collectives for PPO-Q."""
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    rank: int = 0
    world_size: int = 1

    @property
    def primary(self):
        return self.rank == 0

    def wrap(self, model):
        if self.world_size == 1:
            return model
        ids = [self.device.index] if self.device.type == "cuda" else None
        # The model has no running batch statistics. Rollouts bypass this wrapper.
        return DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False)

    def gather(self, tensor):
        """Return equal-sized tensors in rank order. No implicit autograd."""
        if self.world_size == 1:
            return [tensor]
        tensor = tensor.contiguous()
        parts = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(parts, tensor)
        return parts

    def gather_episodes(self, episodes):
        if self.world_size == 1:
            return episodes
        # Different ranks can finish different numbers of episodes. All ranks
        # enter this collective exactly once per rollout, even with zero events.
        parts = [None] * self.world_size
        dist.all_gather_object(parts, episodes)
        return sorted((event for part in parts for event in part), key=lambda event: event[0])

    def barrier(self):
        if self.world_size > 1:
            if self.device.type == "cuda":
                dist.barrier(device_ids=[self.device.index])
            else:
                dist.barrier()

    @torch.no_grad()
    def check_parameters(self, model):
        """Check the final PPO model once, outside the timed training loop."""
        params = torch.nn.utils.parameters_to_vector(model.parameters())
        if self.world_size == 1:
            if not torch.isfinite(params).all():
                raise FloatingPointError("Non-finite PPO parameters")
            return None
        reference = params.clone()
        dist.broadcast(reference, src=0)
        difference = (params - reference).abs().max()
        # Propagate failures to every worker before rank zero publishes weights.
        errors = torch.stack(self.gather(difference.reshape(1)))
        if not torch.isfinite(errors).all() or errors.max().item() != 0:
            raise RuntimeError(f"PPO replicas differ or contain non-finite values: {errors.tolist()}")
        return errors.max().item()

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def _select_device(local_rank, world_size):
    requested = os.getenv("PPOQ_DEVICE")
    if requested == "cpu":
        return torch.device("cpu")

    # With an explicit list, hide the other cards before the first CUDA probe.
    # A scheduler may already have masked each worker down to a single card.
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if world_size > 1 and visible and visible != "-1":
        cards = [card.strip() for card in visible.split(",")]
        if len(cards) > 1:
            if not all(cards) or len(set(cards)) != len(cards) or len(cards) < world_size:
                raise ValueError("Need one distinct CUDA_VISIBLE_DEVICES entry per local rank")
            os.environ["CUDA_VISIBLE_DEVICES"] = cards[local_rank]
        local_rank = 0

    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if world_size > 1 and device.index is not None:
            raise ValueError("Use PPOQ_DEVICE=cuda and select cards with CUDA_VISIBLE_DEVICES")
        index = local_rank if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"Cannot bind CUDA device {index}. Check CUDA_VISIBLE_DEVICES.")
        torch.cuda.set_device(index)
        return torch.device("cuda", index)
    if world_size > 1 and device.type != "cpu":
        raise ValueError("Distributed training supports CPU/Gloo or CUDA/NCCL (including PCCL)")
    return device


@contextmanager
def training_runtime():
    """Create the process group only for torchrun, and release it even on errors."""
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.environ["RANK"]) if world_size > 1 else 0
    local_rank = int(os.environ["LOCAL_RANK"]) if world_size > 1 else 0
    if not 0 <= rank < world_size or not 0 <= local_rank < world_size:
        raise ValueError("Invalid torchrun ranks")
    device = _select_device(local_rank, world_size)
    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
    try:
        yield Runtime(device, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()
