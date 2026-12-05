"""Schedule dynamic TorchQuantum gates for the Tier 3 state and density kernels."""

import os
import weakref
from numbers import Integral

import torch

from . import memory_opt
from . import triton_tier2_gates as tier2
from . import triton_tier3_fusion as tier3
from .gate_wrapper import _apply_gate_direct_tensor, _get_complex_backend
from .triton_kernels import is_triton_available


def is_triton_fusion_enabled() -> bool:
    return (_get_complex_backend() in ("auto", "triton")
            and is_triton_available()
            and os.environ.get("TQ_TRITON_FUSION", "1").strip().lower()
            not in ("0", "false", "no", "off"))


class _SmallTapeBuffer:
    def __init__(self, device, first_gate):
        self.device_ref = weakref.ref(device)
        self.first_gate = first_gate
        self.grad_enabled = torch.is_grad_enabled()
        self.inference = torch.is_inference_mode_enabled()
        self.ops = []

    def __call__(self):
        device = self.device_ref()
        state = device._get_raw_states()
        need_grad = self.grad_enabled and (
            state.requires_grad or any(p is not None and p.requires_grad for *_, p in self.ops)
        )
        with torch.inference_mode(self.inference), torch.set_grad_enabled(need_grad):
            if len(self.ops) == 1:
                out = _apply_gate_direct_tensor(state, False, *self.first_gate)
            else:
                out = self._apply_tape(state)
            device._set_raw_states(out)

    def _apply_tape(self, state):
        rows, shared, batched = [], [], []
        batch_size = state.shape[0]
        for opcode, b0, b1, inverse, param in self.ops:
            slot, flags = -1, int(inverse)
            if param is not None:
                angle = param.reshape(-1).to(device=state.device, dtype=torch.float32)
                if angle.numel() == 1:
                    slot = len(shared)
                    shared.append(angle)
                else:
                    slot = len(batched)
                    flags |= 2
                    batched.append(angle)
            rows.append((opcode, b0, b1, slot, flags))
        sp = torch.cat(shared) if shared else state.new_empty(0, dtype=torch.float32)
        bp = (torch.stack(batched) if batched
              else state.new_empty((0, batch_size), dtype=torch.float32))
        rows = tuple(rows)
        return tier3.triton_apply_small_tape(state, rows, rows, sp, bp)


def _small_op(name, wires, params, inverse, state, n):
    code = tier3.SMALL_TAPE_OP_MAP.get(name)
    if code is None:
        return None
    if isinstance(code, tuple):
        code, adjoint = code
        inverse ^= adjoint
    arity = 2 if code >= tier3.OP_CNOT else 1
    if (len(wires) != arity or len(set(wires)) != arity
            or any(not isinstance(w, Integral) or not 0 <= w < n for w in wires)):
        return None
    if tier3.OP_RX <= code <= tier3.OP_PHASESHIFT or code >= tier3.OP_RZZ:
        if not tier2.can_use_triton_tier2_angle(params, state):
            return None
    elif params is not None:
        return None
    return code, n - 1 - wires[0], n - 1 - wires[1] if arity == 2 else 0, inverse, params


class _LargeFusionBuffer:
    def __init__(self, device, mode, tensor):
        self.device_ref = weakref.ref(device)
        self.mode = mode
        self.angle_device = tensor.device
        self.grad_enabled = torch.is_grad_enabled()
        self.inference = torch.is_inference_mode_enabled()
        self.pending_1q = {}
        self.pending_cz = []
        self.pending_cx = []

    def _emit(self, name, mat, wires, params=None, inverse=False):
        memory_opt.enqueue_or_apply_fused(self.device_ref(), self.mode, name, mat,
                                          wires, params, inverse)

    @staticmethod
    def _signed(param, inverse):
        if inverse:
            return -param.to(torch.float32)
        return param

    def _flush_wire(self, wire):
        gates = self.pending_1q.pop(wire, ())
        if len(gates) == 2:
            angles = tuple(self._signed(p, inv) for _, p, inv, _ in gates)
            self._emit("_fused_ry_rz_pair", None, (wire,), angles)
        elif gates:
            name, p, inv, mat = gates[0]
            self._emit(name, mat, (wire,), p, inv)

    def _flush_sequence(self, name, pairs):
        if pairs:
            self._emit(name, None, tuple(pairs))
            pairs.clear()

    def barrier(self, wires):
        self._flush_sequence("_fused_cz_sequence", self.pending_cz)
        self._flush_sequence("_fused_cx_sequence", self.pending_cx)
        for wire in wires:
            self._flush_wire(wire)

    def __call__(self):
        with torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad_enabled):
            self.barrier(tuple(self.pending_1q))

    def append(self, name, wires, params, inverse, mat):
        if name in ("cz", "cnot"):
            if name == "cz":
                self._flush_sequence("_fused_cx_sequence", self.pending_cx)
                pairs = self.pending_cz
            else:
                self._flush_sequence("_fused_cz_sequence", self.pending_cz)
                pairs = self.pending_cx
            for wire in wires:
                self._flush_wire(wire)
            pairs.append(tuple(wires))
            return

        # A later rotation must never be emitted ahead of an earlier entangler.
        self._flush_sequence("_fused_cz_sequence", self.pending_cz)
        self._flush_sequence("_fused_cx_sequence", self.pending_cx)
        wire = wires[0]
        if name == "ry":
            self._flush_wire(wire)
        gates = self.pending_1q.setdefault(wire, [])
        if name == "rz" and gates and gates[-1][0] == "rz":
            _, previous, prev_inverse, _ = gates[-1]
            a = self._signed(previous, prev_inverse).to(self.angle_device, torch.float32)
            b = self._signed(params, inverse).to(self.angle_device, torch.float32)
            params = a.reshape(-1, 1) + b.reshape(-1, 1)
            gates[-1] = (name, params, False, mat)
        else:
            gates.append((name, params, inverse, mat))


def try_enqueue_gate(q_device, name, mat, method, wires, params, n_wires, inverse) -> bool:
    if getattr(q_device, "_tq_flushing", True):
        return False
    buf = q_device._tq_fusion_buf
    if not is_triton_fusion_enabled():
        if buf is not None:
            q_device.flush_pending()
        return False

    density = q_device._tq_buffer_name == "densities"
    state = q_device._get_raw_densities() if density else q_device._get_raw_states()
    n = q_device.n_wires
    small_limit = min(8, int(os.environ.get("TQ_FUSION_SMALL_MAX_WIRES", "8")))
    small = not density and 1 <= n <= small_limit
    blocked = small and q_device.__dict__.get("_tq_checkpoint_block")
    mode = memory_opt._device_mode(q_device)
    if buf is not None and (
        buf.grad_enabled != torch.is_grad_enabled()
        or buf.inference != torch.is_inference_mode_enabled()
        or small != isinstance(buf, _SmallTapeBuffer)
        or (isinstance(buf, _LargeFusionBuffer) and mode != buf.mode)
    ):
        q_device.flush_pending()
        buf = None
    if (method != "bmm" or blocked or not state.is_cuda or state.dtype != torch.complex64
            or state.layout != torch.strided or state.is_nested
            or state.ndim != 1 + n * (2 if density else 1) or any(d != 2 for d in state.shape[1:])
            or (isinstance(mat, torch.Tensor) and mat.requires_grad)):
        if buf is not None:
            q_device.flush_pending()
        return False

    if small:
        op = _small_op(name, wires, params, inverse, state, n)
        if op is None:
            if buf is not None:
                q_device.flush_pending()
            return False
        if buf is None:
            q_device._flush_pending_memory()
            first = (name, mat, method, tuple(wires), params, n_wires, inverse)
            buf = _SmallTapeBuffer(q_device, first)
            q_device.__dict__["_tq_fusion_buf"] = buf
        buf.ops.append(op)
        return True

    eligible = ((name in ("ry", "rz") and len(wires) == 1
                 and tier2.can_use_triton_tier2_angle(params, state))
                or (name in ("cz", "cnot") and len(wires) == 2 and params is None))
    supports = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
    if name == "cz" and eligible:
        eligible = tier3.can_use_triton_cz_sequence(state, (wires,), density)
    else:
        eligible = eligible and supports(state, wires)
    if eligible:
        if buf is None:
            buf = _LargeFusionBuffer(q_device, mode, state)
            q_device.__dict__["_tq_fusion_buf"] = buf
        buf.append(name, wires, params, inverse, mat)
        return True
    if buf is not None:
        buf.barrier(wires)
        if not buf.pending_1q:
            q_device.__dict__["_tq_fusion_buf"] = None
    return False
