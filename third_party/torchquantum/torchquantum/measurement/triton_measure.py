"""Fused all-wire Pauli-Z measurement for TorchQuantum's MSB-first state."""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None

__all__ = ["can_use_triton_expval_all_z", "triton_expval_all_z"]

if triton is not None:

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "n_wires"])
    def _tq_expval_all_z_fwd_kernel(
        state_ptr, out_ptr, amp_count, state_batch_stride, n_wires, BLOCK: tl.constexpr,
    ):
        batch = tl.program_id(1)
        batch_base = batch.to(tl.int64) * state_batch_stride
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = amp < amp_count
        offset = 2 * (batch_base + amp)
        re = tl.load(state_ptr + offset, mask=valid, other=0.0)
        im = tl.load(state_ptr + offset + 1, mask=valid, other=0.0)
        prob = re * re + im * im
        single_block = tl.num_programs(0) == 1
        for w in range(n_wires):
            bp = n_wires - 1 - w
            sign = 1.0 - 2.0 * ((amp >> bp) & 1).to(tl.float32)
            partial = tl.sum(prob * sign, axis=0)
            dest = out_ptr + batch * n_wires + w
            if single_block:
                tl.store(dest, partial)
            else:
                tl.atomic_add(dest, partial, sem="relaxed")

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "n_wires"])
    def _tq_expval_all_z_bwd_kernel(
        state_ptr, grad_out_ptr, grad_state_ptr, amp_count, state_batch_stride,
        n_wires, BLOCK: tl.constexpr,
    ):
        batch = tl.program_id(1)
        batch_base = batch.to(tl.int64) * state_batch_stride
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        scale = tl.zeros((BLOCK,), dtype=tl.float32)
        for w in range(n_wires):
            g_w = tl.load(grad_out_ptr + batch * n_wires + w)
            bp = n_wires - 1 - w
            sign = 1.0 - 2.0 * ((amp >> bp) & 1).to(tl.float32)
            scale += g_w * sign
        scale *= 2.0
        valid = amp < amp_count
        offset = 2 * (batch_base + amp)
        re = tl.load(state_ptr + offset, mask=valid, other=0.0)
        im = tl.load(state_ptr + offset + 1, mask=valid, other=0.0)
        tl.store(grad_state_ptr + offset, scale * re, mask=valid)
        tl.store(grad_state_ptr + offset + 1, scale * im, mask=valid)


def can_use_triton_expval_all_z(state: torch.Tensor) -> bool:
    """Return whether the fused kernels support this state."""
    return (
        triton is not None
        and state.is_cuda
        and state.dtype == torch.complex64
        and state.layout == torch.strided
        and 2 <= state.ndim <= 31
        and state.shape[0] <= 65535
        and all(size == 2 for size in state.shape[1:])
    )


def _packed(tensor):
    return tensor.resolve_conj().resolve_neg().contiguous()


def _launch_config(amp_count):
    if amp_count <= 16:
        return 16, 1, None
    if amp_count <= 64:
        return 64, 2, None
    if amp_count <= 256:
        return 256, 4, None
    if amp_count < 4096:
        return 1024, 8, None
    if amp_count <= 1048576:
        return 2048, 4, 1
    return 2048, 8, None


class _TritonExpvalAllZ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state):
        # Packing a strided view can create a copy under forward's no-grad mode.
        ctx.saved_state = state.requires_grad
        state = _packed(state)
        if ctx.saved_state:
            ctx.save_for_backward(state)
        batch = state.shape[0]
        n_wires = state.ndim - 1
        amp_count = 1 << n_wires
        block, warps, stages = _launch_config(amp_count)
        extra = {"num_stages": stages} if stages is not None else {}
        allocate = torch.zeros if amp_count > block else torch.empty
        out = allocate((batch, n_wires), device=state.device, dtype=torch.float32)
        if batch:
            grid = (triton.cdiv(amp_count, block), batch)
            with torch.cuda.device(state.device):
                _tq_expval_all_z_fwd_kernel[grid](
                    torch.view_as_real(state), out, amp_count, amp_count, n_wires,
                    BLOCK=block, num_warps=warps, **extra,
                )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        if not ctx.saved_state or not ctx.needs_input_grad[0]:
            return None
        (state,) = ctx.saved_tensors
        grad_state = torch.empty_like(state)
        batch = state.shape[0]
        if batch:
            n_wires = state.ndim - 1
            amp_count = 1 << n_wires
            block, warps, stages = _launch_config(amp_count)
            extra = {"num_stages": stages} if stages is not None else {}
            grid = (triton.cdiv(amp_count, block), batch)
            with torch.cuda.device(state.device):
                _tq_expval_all_z_bwd_kernel[grid](
                    torch.view_as_real(state), _packed(grad_out.to(dtype=torch.float32)),
                    torch.view_as_real(grad_state), amp_count, amp_count, n_wires,
                    BLOCK=block, num_warps=warps, **extra,
                )
        return grad_state


def triton_expval_all_z(state: torch.Tensor) -> torch.Tensor:
    """Return float32 expectations in wire order. Index columns to select wires."""
    if triton is None:
        raise RuntimeError("Triton is required for fused Pauli-Z measurement")
    if not can_use_triton_expval_all_z(state):
        raise ValueError(
            "Expected a strided complex64 CUDA/PPU state of shape (B, 2, ..., 2) "
            "with 1 to 30 wires and at most 65535 batches"
        )
    return _TritonExpvalAllZ.apply(state)
