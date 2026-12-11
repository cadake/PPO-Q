"""Block checkpointing and reverse unitary differentiation for dynamic gates."""

import os
import weakref
from typing import NamedTuple, Optional

import torch
from torch.autograd.function import once_differentiable

from ..backend_config import activate_config, resolve_triton_config
from .triton_gate_registry import try_registered_bwd_direct
from . import triton_tier2_gates as tier2
from .gate_wrapper import (
    _MATRIX_PARAMS, _apply_gate_direct_tensor, _build_gate_matrix,
    _should_use_triton,
)
from .triton_kernels import is_triton_available, triton_unitary_bwd_direct
from .triton_tier3_fusion import _SMALL_TAPE_BWD_CLS
from .reset import reset as _eager_reset

__all__ = ["checkpoint_block", "flush_device", "get_memory_mode"]


def get_memory_mode(q_device=None) -> str:
    return resolve_triton_config(q_device).memory_mode


def _device_mode(q_device, config=None) -> str:
    if q_device.__dict__.get("_tq_checkpoint_block"):
        return "checkpoint"
    return (config or resolve_triton_config(q_device)).memory_mode


def flush_device(q_device):
    """Materialize all pending gates, preserving their autograd connections."""
    q_device.flush_pending()


def checkpoint_block(fn, q_device, *args, **kwargs):
    """Run fn(q_device, *args, **kwargs) as one checkpoint block and return its result.

    Reading the state inside fn materializes the gates up to that read. Python
    side effects run once because backward replays only recorded tensor gates.
    """
    flush_device(q_device)
    previous = q_device.__dict__.get("_tq_checkpoint_block", False)
    q_device.__dict__["_tq_checkpoint_block"] = True
    try:
        return fn(q_device, *args, **kwargs)
    finally:
        try:
            flush_device(q_device)
        finally:
            q_device.__dict__["_tq_checkpoint_block"] = previous


def _segment_limit(q_device, mode, is_density):
    if mode == "adjoint":
        # Each tape endpoint becomes the exact forward anchor of a reverse sweep.
        return max(0, int(os.environ.get("TQ_ADJOINT_REANCHOR", "0")))
    if q_device.__dict__.get("_tq_checkpoint_block"):
        return 0
    size = os.environ.get("TQ_CHECKPOINT_SEGMENT_SIZE", "auto").strip().lower()
    if size == "auto":
        return max(4, q_device.n_wires) if is_density else max(8, 2 * q_device.n_wires)
    size = int(size)
    if size < 1:
        raise ValueError("TQ_CHECKPOINT_SEGMENT_SIZE must be auto or a positive integer")
    return size


class _Gate(NamedTuple):
    name: str
    mat: object
    method: str
    wires: tuple
    slots: tuple
    n_wires: Optional[int]
    inverse: bool

    def parameter(self, params):
        if len(self.slots) == 2:
            return tuple(params[i] for i in self.slots)
        return params[self.slots[0]] if self.slots else None

    def apply(self, tensor, is_density, param, reverse=False, config=None):
        # A directly supplied trainable matrix is also a checkpoint input.
        mat = self.mat
        if mat is None and len(self.slots) == 1:
            mat, param = param, None
        return _apply_gate_direct_tensor(
            tensor, is_density, self.name, mat, self.method, self.wires,
            param, self.n_wires, self.inverse ^ reverse, config=config,
        )


def _replay(state, is_density, ops, params, config):
    for op in ops:
        state = op.apply(state, is_density, op.parameter(params), config=config)
    return state


class _CheckpointSegmentFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, init_state, is_density, ops, config, *params):
        ctx.config = config
        ctx.is_density, ctx.ops = is_density, ops
        ctx.save_for_backward(init_state, *params)
        return _replay(init_state, is_density, ops, params, config)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        needed = (ctx.needs_input_grad[0], *ctx.needs_input_grad[4:])
        with activate_config(ctx.config), torch.enable_grad():
            inputs = [
                value.detach().requires_grad_(need)
                for value, need in zip(ctx.saved_tensors, needed)
            ]
            state, *params = inputs
            out = _replay(state, ctx.is_density, ctx.ops, params, ctx.config)
            targets = [value for value in inputs if value.requires_grad]
            grads = (torch.autograd.grad(out, targets, grad_out, allow_unused=True)
                     if out.requires_grad else (None,) * len(targets))
        grads = iter(grads)
        dx, *dp = [next(grads) if need else None for need in needed]
        return dx, None, None, None, *dp


def _parameter_vjp(op, psi, param, lam, need_lam, config):
    """Differentiate one gate at its reconstructed input."""
    if op.name == "_fused_ry_rz_pair":
        ry, rz = param
        dx, dy, dz = tier2.triton_ry_rz_pair_bwd_direct(
            psi, ry, rz, lam, op.wires[0], op.inverse, need_lam,
            ry.requires_grad, rz.requires_grad,
        )
        return dx, (dy, dz)
    fused_matrix = _should_use_triton(psi, op.wires)
    if config.uses_specialized_gates and is_triton_available():
        direct = try_registered_bwd_direct(op.name, psi, param, lam, op.wires, op.inverse, need_lam)
        if direct is not None:
            return direct

    p = param.detach().requires_grad_()
    if fused_matrix and op.mat is not None:
        with torch.enable_grad():
            mat = _build_gate_matrix(op.name, op.mat, p, op.n_wires, op.inverse).to(psi)
        dx, dm = triton_unitary_bwd_direct(psi, mat, lam, op.wires, need_lam, True)
        dp = torch.autograd.grad(mat, p, dm, allow_unused=True)[0] if mat.requires_grad else None
        return dx, dp

    with torch.enable_grad():
        x = psi.detach().requires_grad_(need_lam)
        out = op.apply(x, False, p, config=config)
        if need_lam:
            return torch.autograd.grad(out, (x, p), lam, allow_unused=True)
        dp = torch.autograd.grad(out, p, lam, allow_unused=True)[0] if out.requires_grad else None
        return None, dp


class _AdjointTapeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, init_state_or_dummy, final_state, ops, config, *params):
        ctx.config = config
        ctx.ops = ops
        ctx.save_for_backward(final_state, *params)
        return final_state.view_as(final_state)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        with activate_config(ctx.config):
            psi, *params = ctx.saved_tensors
            need_input = ctx.needs_input_grad[0]
            need_params = ctx.needs_input_grad[4:]
            ops = ctx.ops
            earliest_param_idx = next(
                (k for k, op in enumerate(ops) if any(need_params[i] for i in op.slots)),
                len(ops),
            )
            earliest_needed_idx = 0 if need_input else earliest_param_idx
            grad_accum = [None] * len(params)
            lam = grad_out
            for k in range(len(ops) - 1, earliest_needed_idx - 1, -1):
                op = ops[k]
                p = op.parameter(params)
                if k >= earliest_param_idx:
                    psi = op.apply(psi, False, p, reverse=True, config=ctx.config)
                else:
                    psi = None
                if not any(need_params[i] for i in op.slots):
                    lam = op.apply(lam, False, p, reverse=True, config=ctx.config)
                else:
                    lam, dp = _parameter_vjp(op, psi, p, lam, need_input or k > earliest_needed_idx, ctx.config)
                    for slot, grad in zip(op.slots, dp if len(op.slots) == 2 else (dp,)):
                        if grad is not None and need_params[slot]:
                            grad = grad.reshape_as(params[slot]).to(params[slot])
                            previous = grad_accum[slot]
                            grad_accum[slot] = grad if previous is None else previous + grad
            return lam if need_input else None, None, None, None, *grad_accum


class _PendingGates:
    """Callable flush hook. Only the device buffer owns the evolving state."""

    def __init__(self, q_device, mode, is_density, state, config):
        self.config = config
        self.device_ref = weakref.ref(q_device)
        self.mode = mode
        self.is_density = is_density
        self.limit = _segment_limit(q_device, mode, is_density)
        self.ops = []
        self.params = []
        self.slots = {}
        # The input is needed only as a gradient edge, never for uncomputation.
        self.init_state = state if mode == "adjoint" and state.requires_grad else None

    def append(self, q_device, state, name, mat, method, wires, param, n_wires, inverse):
        angles = param if isinstance(param, tuple) else (() if param is None else (param,))
        slots = []
        for value in angles:
            slot = self.slots.setdefault(id(value), len(self.params))
            if slot == len(self.params):
                self.params.append(value)
            slots.append(slot)
        op = _Gate(name, mat, method, tuple(wires), tuple(slots), n_wires, inverse)
        if self.mode == "adjoint":
            with torch.no_grad():
                q_device._set_raw_states(op.apply(state, False, param, config=self.config))
        self.ops.append(op)

    def __call__(self):
        with activate_config(self.config):
            q_device = self.device_ref()
            state = q_device._get_raw_densities() if self.is_density else q_device._get_raw_states()
            need_params = any(p.requires_grad for p in self.params)
            ops = tuple(self.ops)
            # The read which triggered this flush can itself be inside no_grad.
            if self.mode == "adjoint":
                if self.init_state is None and not need_params:
                    return
                init = self.init_state if self.init_state is not None else state.new_empty(0)
                with torch.inference_mode(False), torch.enable_grad():
                    state = _AdjointTapeFunction.apply(init, state, ops, self.config, *self.params)
            elif state.requires_grad or need_params:
                with torch.inference_mode(False), torch.enable_grad():
                    state = _CheckpointSegmentFunction.apply(state, self.is_density, ops, self.config, *self.params)
            else:
                with torch.no_grad():
                    state = _replay(state, self.is_density, ops, self.params, self.config)
            if self.is_density:
                q_device._set_raw_densities(state)
            else:
                q_device._set_raw_states(state)


_NONUNITARY_NAMES = _MATRIX_PARAMS | {"reset"}
_NONUNITARY_PARTS = ("channel", "noise", "kraus", "damping", "depolarizing")


def _reset(q_device, wires, inverse=False):
    # reset indexes its input in place. Give it writable storage when the
    # public buffer is a checkpoint output or aliases the saved adjoint anchor.
    state = q_device.states
    if isinstance(state.grad_fn, (_AdjointTapeFunction._backward_cls,
                                  _CheckpointSegmentFunction._backward_cls, _SMALL_TAPE_BWD_CLS)):
        q_device.states = state.clone()
    return _eager_reset(q_device, wires, inverse)


def try_enqueue_gate(q_device, name, mat, method, wires, params, n_wires, inverse, config=None):
    """Consume an eligible gate, or leave the device ready for eager execution."""
    if getattr(q_device, "_tq_flushing", True):
        return False
    config = config or resolve_triton_config(q_device)
    return _enqueue(q_device, _device_mode(q_device, config), name, mat, method, wires,
                    params, n_wires, inverse, config)


def enqueue_or_apply_fused(q_device, mode, name, mat, wires, params=None, inverse=False, config=None):
    """Stage one emits in circuit order, even during a device-wide flush."""
    config = config or resolve_triton_config(q_device)
    if _enqueue(q_device, mode, name, mat, "bmm", wires, params, None, inverse, config):
        return
    apply_after_pending_memory(q_device, name, mat, "bmm", wires, params, None, inverse, config)


def apply_after_pending_memory(q_device, name, mat, method, wires, params, n_wires, inverse, config=None):
    """Execute a gate whose dependencies have already left the fusion buffer."""
    q_device._flush_pending_memory()
    density = q_device._tq_buffer_name == "densities"
    state = q_device._get_raw_densities() if density else q_device._get_raw_states()
    config = config or resolve_triton_config(q_device)
    out = _apply_gate_direct_tensor(state, density, name, mat, method, wires, params, n_wires, inverse,
                                    config=config)
    if density:
        q_device._set_raw_densities(out)
    else:
        q_device._set_raw_states(out)


def _enqueue(q_device, mode, name, mat, method, wires, params, n_wires, inverse, config):
    if mode == "none" or not torch.is_grad_enabled():
        return False
    is_density = q_device._tq_buffer_name == "densities"
    if is_density:
        mode = "checkpoint"
    if isinstance(mat, torch.Tensor) and mat.requires_grad:
        if mode == "adjoint" or params is not None:
            return False
        params, mat = mat, None
    pending = q_device._tq_pending_flush
    if pending is not None and (not isinstance(pending, _PendingGates) or pending.mode != mode
                                or pending.config != config):
        q_device._flush_pending_memory()
        pending = None
    state = q_device._get_raw_densities() if is_density else q_device._get_raw_states()
    if mode == "adjoint" and (
        method != "bmm" or state.dtype != torch.complex64 or name in _NONUNITARY_NAMES
        or any(part in name.lower() for part in _NONUNITARY_PARTS)
        or (isinstance(params, torch.Tensor) and params.is_complex())
    ):
        return False

    if pending is None:
        pending = _PendingGates(q_device, mode, is_density, state, config)
    pending.append(q_device, state, name, mat, method, wires, params, n_wires, inverse)
    q_device.__dict__["_tq_pending_flush"] = pending
    if pending.limit and len(pending.ops) == pending.limit:
        q_device._flush_pending_memory()
    return True
