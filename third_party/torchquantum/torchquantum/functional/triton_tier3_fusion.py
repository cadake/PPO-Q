"""Fused CZ sequences and reversible, register-resident small statevector tapes."""

from functools import lru_cache
from numbers import Integral

import torch
from torch.autograd.function import once_differentiable

from .triton_kernels import _packed, is_triton_available, triton
from .triton_tier2_gates import _bits, _wires

OP_H, OP_X, OP_Y, OP_Z, OP_S, OP_T = range(6)
OP_RX, OP_RY, OP_RZ, OP_PHASESHIFT = range(6, 10)
OP_CNOT, OP_CZ, OP_SWAP, OP_RZZ, OP_CRZ, OP_CU1 = range(10, 16)

SMALL_TAPE_OP_MAP = {
    "hadamard": OP_H, "h": OP_H, "paulix": OP_X, "x": OP_X,
    "pauliy": OP_Y, "y": OP_Y, "pauliz": OP_Z, "z": OP_Z,
    "s": OP_S, "sdg": (OP_S, True), "t": OP_T, "tdg": (OP_T, True),
    "rx": OP_RX, "ry": OP_RY, "rz": OP_RZ, "phaseshift": OP_PHASESHIFT,
    "u1": OP_PHASESHIFT, "cnot": OP_CNOT, "cx": OP_CNOT, "cz": OP_CZ,
    "swap": OP_SWAP, "rzz": OP_RZZ, "crz": OP_CRZ, "cu1": OP_CU1, "cphase": OP_CU1,
}

if triton is not None:
    import triton.language as tl

    from .triton_tier2_gates import _load_complex, _store_complex

    # JIT globals must be constexpr. Keep the public metadata opcodes plain integers.
    _H, _X, _Y, _Z, _S, _T = map(tl.constexpr, (OP_H, OP_X, OP_Y, OP_Z, OP_S, OP_T))
    _RX, _RY, _RZ, _PHASE = map(tl.constexpr, (OP_RX, OP_RY, OP_RZ, OP_PHASESHIFT))
    _CX, _CZ, _SWAP = map(tl.constexpr, (OP_CNOT, OP_CZ, OP_SWAP))
    _RZZ, _CRZ, _CU1 = map(tl.constexpr, (OP_RZZ, OP_CRZ, OP_CU1))

    @triton.jit(do_not_specialize=("seq_len", "n_elements", "state_batch_stride"))
    def _tq_cz_sequence_kernel(state_ptr, out_ptr, bit_a_ptr, bit_b_ptr, seq_len,
                               n_elements, state_batch_stride, BLOCK: tl.constexpr):
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        idx = (offset & (state_batch_stride - 1)).to(tl.int32)
        flip = tl.full((BLOCK,), 0, tl.int32)
        for k in range(0, seq_len):
            ba = tl.load(bit_a_ptr + k)
            bb = tl.load(bit_b_ptr + k)
            flip ^= ((idx >> ba) & 1) & ((idx >> bb) & 1)
        re, im = _load_complex(state_ptr, offset, offset < n_elements)
        _store_complex(out_ptr, offset, offset < n_elements,
                       tl.where(flip != 0, -re, re), tl.where(flip != 0, -im, im))

    @triton.jit
    def _read_op(meta, shared, batch, pc, b, B, TILE_B: tl.constexpr):
        row = meta + pc * 5
        op, b0, b1 = tl.load(row), tl.load(row + 1), tl.load(row + 2)
        slot, flags = tl.load(row + 3), tl.load(row + 4)
        theta = tl.full((TILE_B,), 0.0, tl.float32)
        if slot >= 0:
            if (flags & 2) != 0:
                theta = tl.load(batch + slot.to(tl.int64) * B + b, mask=b < B, other=0.0)
            else:
                theta = theta + tl.load(shared + slot)
        return op, b0, b1, slot, flags, theta

    @triton.jit
    def _gather_2d(re, im, src, TILE_B: tl.constexpr, N_DIM: tl.constexpr):
        indices = tl.broadcast_to(src[None, :], (TILE_B, N_DIM))
        return tl.gather(re, indices, axis=1), tl.gather(im, indices, axis=1)

    @triton.jit
    def _phase_coeff(op, q0, q1):
        # Eigenvalues of A for diagonal gates U(theta) = exp(i theta A).
        if op == _PHASE:
            coeff = q0.to(tl.float32)
        elif op == _CU1:
            coeff = (q0 & q1).to(tl.float32)
        elif op == _RZZ:
            coeff = tl.where(q0 != q1, 0.5, -0.5)
        elif op == _CRZ:
            coeff = tl.where(q0 != 0, tl.where(q1 != 0, 0.5, -0.5), 0.0)
        else:  # RZ
            coeff = tl.where(q0 != 0, 0.5, -0.5)
        return coeff

    @triton.jit
    def _apply_op_2d(re, im, amp, op, b0, b1, inv, theta,
                     TILE_B: tl.constexpr, N_DIM: tl.constexpr):
        q0, q1 = (amp >> b0) & 1, (amp >> b1) & 1
        high = q0[None, :] != 0
        sign = tl.where(inv != 0, -1.0, 1.0)
        if (op <= _Y) | (op == _RX) | (op == _RY):
            pr, pi = _gather_2d(re, im, amp ^ (1 << b0), TILE_B, N_DIM)
            if op == _H:
                scale = 0.7071067811865476
                yr = (pr + tl.where(high, -re, re)) * scale
                yi = (pi + tl.where(high, -im, im)) * scale
            elif op == _X:
                yr, yi = pr, pi
            elif op == _Y:
                yr, yi = tl.where(high, -pi, pi), tl.where(high, pr, -pr)
            else:
                half = theta * (0.5 * sign)
                c, s = tl.cos(half)[:, None], tl.sin(half)[:, None]
                if op == _RX:
                    yr, yi = c * re + s * pi, c * im - s * pr
                else:  # RY
                    s_row = tl.where(high, s, -s)
                    yr, yi = c * re + s_row * pr, c * im + s_row * pi
        elif (op == _CX) | (op == _SWAP):
            if op == _CX:
                src = amp ^ (q0 << b1)
            else:
                diff = q0 ^ q1
                src = amp ^ (diff << b0) ^ (diff << b1)
            yr, yi = _gather_2d(re, im, src, TILE_B, N_DIM)
        elif (op == _Z) | (op == _CZ):
            active = high & ((op == _Z) | (q1[None, :] != 0))
            yr, yi = tl.where(active, -re, re), tl.where(active, -im, im)
        elif (op == _S) | (op == _T):
            if op == _S:
                rot_r, rot_i = -sign * im, sign * re
            else:
                rot_r = (re - sign * im) * 0.7071067811865476
                rot_i = (im + sign * re) * 0.7071067811865476
            yr, yi = tl.where(high, rot_r, re), tl.where(high, rot_i, im)
        else:
            coeff = _phase_coeff(op, q0, q1)[None, :]
            scale = tl.where((op == _PHASE) | (op == _CU1), 1.0, 0.5)
            angle = theta * (sign * scale)
            c, s = tl.cos(angle)[:, None], tl.sin(angle)[:, None]
            c = tl.where(coeff != 0, c, 1.0)
            s = tl.where(coeff < 0, -s, tl.where(coeff > 0, s, 0.0))
            yr, yi = c * re - s * im, s * re + c * im
        return yr, yi

    @triton.jit
    def _angle_gradient(pr, pi, lr, li, amp, op, b0, b1, inv,
                        TILE_B: tl.constexpr, N_DIM: tl.constexpr):
        q0 = (amp >> b0) & 1
        if (op == _RX) | (op == _RY):
            xr, xi = _gather_2d(pr, pi, amp ^ (1 << b0), TILE_B, N_DIM)
            if op == _RX:
                term = 0.5 * (lr * xi - li * xr)
            else:
                term = tl.where(q0[None, :] != 0, 0.5, -0.5) * (lr * xr + li * xi)
        else:
            coeff = _phase_coeff(op, q0, (amp >> b1) & 1)
            term = coeff[None, :] * (li * pr - lr * pi)
        return tl.where(inv != 0, -1.0, 1.0) * tl.sum(term, axis=1)

    @triton.jit(do_not_specialize=("B", "n_ops"))
    def _tq_small_tape_fwd_kernel(state, out, meta, shared, batch, B, n_ops,
                                  TILE_B: tl.constexpr, N_DIM: tl.constexpr):
        b = tl.program_id(0).to(tl.int64) * TILE_B + tl.arange(0, TILE_B)
        amp = tl.arange(0, N_DIM)
        idx = b[:, None] * N_DIM + amp[None, :]
        mask = b[:, None] < B
        re, im = _load_complex(state, idx, mask)
        for pc in range(0, n_ops):
            op, b0, b1, slot, flags, theta = _read_op(meta, shared, batch, pc, b, B, TILE_B)
            re, im = _apply_op_2d(re, im, amp, op, b0, b1, flags & 1, theta, TILE_B, N_DIM)
        _store_complex(out, idx, mask, re, im)

    @triton.jit(do_not_specialize=("B", "n_ops"))
    def _tq_small_tape_bwd_kernel(final_state, grad_out, grad_state, meta, shared, batch,
                                  grad_shared, grad_batch, B, n_ops, TILE_B: tl.constexpr,
                                  N_DIM: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                                  NEED_SHARED: tl.constexpr, NEED_BATCH: tl.constexpr):
        b = tl.program_id(0).to(tl.int64) * TILE_B + tl.arange(0, TILE_B)
        amp = tl.arange(0, N_DIM)
        idx = b[:, None] * N_DIM + amp[None, :]
        valid = b < B
        lr, li = _load_complex(grad_out, idx, valid[:, None])
        if NEED_SHARED or NEED_BATCH:
            pr, pi = _load_complex(final_state, idx, valid[:, None])
        for step in range(0, n_ops):
            pc = n_ops - 1 - step
            op, b0, b1, slot, flags, theta = _read_op(meta, shared, batch, pc, b, B, TILE_B)
            inv = flags & 1
            if NEED_SHARED or NEED_BATCH:
                if slot >= 0:
                    if (flags & 2) != 0:
                        if NEED_BATCH:
                            dt = _angle_gradient(pr, pi, lr, li, amp, op, b0, b1, inv, TILE_B, N_DIM)
                            tl.store(grad_batch + slot.to(tl.int64) * B + b, dt, mask=valid)
                    else:
                        if NEED_SHARED:
                            dt = _angle_gradient(pr, pi, lr, li, amp, op, b0, b1, inv, TILE_B, N_DIM)
                            total = tl.sum(tl.where(valid, dt, 0.0), axis=0)
                            tl.atomic_add(grad_shared + slot, total)
                pr, pi = _apply_op_2d(pr, pi, amp, op, b0, b1, inv ^ 1, theta, TILE_B, N_DIM)
            lr, li = _apply_op_2d(lr, li, amp, op, b0, b1, inv ^ 1, theta, TILE_B, N_DIM)
        if NEED_STATE_GRAD:
            _store_complex(grad_state, idx, valid[:, None], lr, li)


def _state_wires(state, max_wires, density=False):
    if (not isinstance(state, torch.Tensor) or not state.is_cuda or state.dtype != torch.complex64
            or state.layout != torch.strided or state.is_nested
            or not 1 <= state.ndim - 1 <= max_wires or any(d != 2 for d in state.shape[1:])):
        raise ValueError(f"expected a complex64 CUDA/PPU state with 1 to {max_wires} binary axes")
    if not is_triton_available():
        raise RuntimeError("Triton is required for tier 3 fusion")
    axes = state.ndim - 1
    if density and axes % 2:
        raise ValueError("density requires paired ket and bra axes")
    return axes // 2 if density else axes


def _cz_bits(state, wire_pairs, density):
    n = _state_wires(state, 30, density)
    pairs = tuple(_bits(state, _wires(pair, n, 2)) for pair in wire_pairs)
    if density:
        pairs += tuple((a - n, b - n) for a, b in pairs)
    return pairs


def can_use_triton_cz_sequence(tensor, wire_pairs, density=False) -> bool:
    """Check the state shape and all logical wire pairs."""
    try:
        _cz_bits(tensor, wire_pairs, density)
    except (TypeError, ValueError, RuntimeError):
        return False
    return True


@lru_cache(maxsize=512)
def _cz_metadata(device, pairs):
    # Cache ordinary tensors even if the first call occurs under inference_mode.
    with torch.inference_mode(False):
        return torch.tensor(tuple(zip(*pairs)), dtype=torch.int32, device=device).unbind()


def _cz_launch(state, bit_a, bit_b):
    state = _packed(state)
    out = torch.empty_like(state)
    if state.numel():
        if state.numel() >= 65536:
            block, options = 1024, {"num_stages": 1}
        else:
            block, options = 256, {}
        with torch.cuda.device(state.device):
            bit_a.record_stream(torch.cuda.current_stream())
            bit_b.record_stream(torch.cuda.current_stream())
            _tq_cz_sequence_kernel[(triton.cdiv(state.numel(), block),)](
                torch.view_as_real(state), torch.view_as_real(out), bit_a, bit_b,
                bit_a.numel(), state.numel(), 1 << (state.ndim - 1),
                BLOCK=block, num_warps=4, **options)
    return out


class _ApplyCZSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, bit_a, bit_b):
        ctx.save_for_backward(bit_a, bit_b)
        return _cz_launch(state, bit_a, bit_b)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        return _cz_launch(grad_out, *ctx.saved_tensors), None, None


def _cz_sequence(state, wire_pairs, density):
    pairs = _cz_bits(state, wire_pairs, density)
    if not pairs:
        return state.clone()
    return _ApplyCZSequence.apply(state, *_cz_metadata(state.device, pairs))


def triton_apply_cz_sequence(state, wire_pairs) -> torch.Tensor:
    """Apply the CZ pairs on MSB-first logical wires in one statevector pass."""
    return _cz_sequence(state, wire_pairs, False)


def triton_apply_cz_sequence_density(density, wire_pairs) -> torch.Tensor:
    """Apply the ket and bra CZ phases together in one density-matrix pass."""
    return _cz_sequence(density, wire_pairs, True)


@lru_cache(maxsize=512)
def _tape_metadata(device, key, rows, n_wires, n_shared, n_batch):
    batch_slots = set()
    validated = []
    for row in rows:
        if len(row) != 5 or not all(isinstance(x, Integral) for x in row):
            raise ValueError("expected five integers per tape row")
        op, b0, b1, slot, flags = map(int, row)
        if not OP_H <= op <= OP_CU1 or not 0 <= flags <= 3:
            raise ValueError("invalid tape opcode or flags")
        if not 0 <= b0 < n_wires:
            raise ValueError("first bit position is outside the state")
        if op >= OP_CNOT:
            if not 0 <= b1 < n_wires or b0 == b1:
                raise ValueError("two-wire gates require two distinct in-range bit positions")
        else:
            b1 = 0  # Unused bit positions may be supplied as -1.
        if OP_RX <= op <= OP_PHASESHIFT or op >= OP_RZZ:
            batched = bool(flags & 2)
            if not 0 <= slot < (n_batch if batched else n_shared):
                raise ValueError("parameter slot is outside the packed parameter tensor")
            if batched:
                if slot in batch_slots:
                    raise ValueError("each batched operation needs its own packed parameter row")
                batch_slots.add(slot)
        elif slot != -1 or flags & 2:
            raise ValueError("fixed gates require slot -1 and no batch parameter flag")
        validated.append((op, b0, b1, slot, flags))
    with torch.inference_mode(False):
        meta = torch.tensor(validated, dtype=torch.int32, device=device).reshape(-1, 5)
    return meta, len(batch_slots) == n_batch


def _tape_launch(kernel, state, meta, pointers, *, is_backward: bool = False, **options):
    B = state.shape[0]
    if B:
        dim = 1 << (state.ndim - 1)
        if is_backward:
            if dim <= 16:
                tile, warps = 4, 4
            else:
                tile = min(8, 256 // dim)
                warps = 4 if tile * dim >= 128 else 2
            options.setdefault("num_stages", 1)
        elif dim <= 16:
            tile, warps = 16, 8
            options.setdefault("num_stages", 1)
        else:
            tile = min(16, 256 // dim)
            warps = 4 if tile * dim >= 128 else 2
        with torch.cuda.device(state.device):
            meta.record_stream(torch.cuda.current_stream())
            kernel[(triton.cdiv(B, tile),)](*pointers, B, meta.shape[0], TILE_B=tile,
                                            N_DIM=dim, num_warps=warps, **options)


def _tape_forward(state, meta, shared, batch):
    state = _packed(state)
    out = torch.empty_like(state)
    _tape_launch(_tq_small_tape_fwd_kernel, state, meta,
                 (torch.view_as_real(state), torch.view_as_real(out), meta, shared, batch))
    return out


class _ApplySmallTape(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, meta, shared, batch, all_batch_slots_used):
        out = _tape_forward(state, meta, shared, batch)
        ctx.all_batch_slots_used = all_batch_slots_used
        need_angles = ((shared.requires_grad and shared.numel() > 0)
                       or (batch.requires_grad and batch.numel() > 0))
        ctx.save_for_backward(meta, shared, batch, out if need_angles else None)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        meta, shared, batch, final_state = ctx.saved_tensors
        need_state, _, need_shared, need_batch, _ = ctx.needs_input_grad
        grad_out = _packed(grad_out)
        dx = torch.empty_like(grad_out) if need_state else None
        ds = torch.zeros_like(shared) if need_shared else None
        db = None
        if need_batch:
            db = (torch.empty_like(batch) if ctx.all_batch_slots_used else torch.zeros_like(batch))
        # Unused pointers still have a concrete element type at JIT time.
        g = torch.view_as_real(grad_out)
        pointers = (torch.view_as_real(final_state) if final_state is not None else g, g,
                    torch.view_as_real(dx) if need_state else g, meta, shared, batch,
                    ds if need_shared else shared, db if need_batch else batch)
        _tape_launch(_tq_small_tape_bwd_kernel, grad_out, meta, pointers, is_backward=True,
                     NEED_STATE_GRAD=need_state, NEED_SHARED=need_shared and shared.numel() > 0,
                     NEED_BATCH=need_batch and batch.numel() > 0)
        return dx, None, ds, db, None


_SMALL_TAPE_BWD_CLS = _ApplySmallTape._backward_cls


def triton_apply_small_tape(state, ops_meta_key, ops_meta_rows, shared_params,
                            batch_params) -> torch.Tensor:
    """Apply a tape to a batch of 1–8 qubit pure states.

    Supply a hashable tape key and CPU integer rows (opcode, b0, b1, slot, flags).
    Bits are physical positions: logical wire w maps to n_wires - 1 - w.
    For controlled gates b0 is the control. Fixed gates use slot -1.
    Flag bits 0 and 1 select the inverse gate and a batched parameter respectively.
    Pack repeated batched angles into distinct rows (e.g. with torch.stack) so
    autograd sums their gradients back to the original tensor.
    """
    n = _state_wires(state, 8)
    for params, rank in ((shared_params, 1), (batch_params, 2)):
        if (not isinstance(params, torch.Tensor) or params.device != state.device
                or params.dtype != torch.float32 or params.layout != torch.strided
                or params.is_nested or params.ndim != rank):
            raise ValueError("expected float32 shared [S] and batch [P, B] tensors on the state device")
    if batch_params.shape[1] != state.shape[0]:
        raise ValueError("packed batch parameters must match the state batch size")
    if isinstance(ops_meta_rows, torch.Tensor):
        if (ops_meta_rows.device.type != "cpu" or ops_meta_rows.ndim != 2
                or ops_meta_rows.shape[1] != 5):
            raise ValueError("tensor tape metadata must have shape [n_ops, 5] on the CPU")
        ops_meta_rows = ops_meta_rows.tolist()
    rows = tuple(tuple(row) for row in ops_meta_rows)
    meta, all_used = _tape_metadata(state.device, ops_meta_key, rows, n,
                                    shared_params.shape[0], batch_params.shape[0])
    shared, batch = _packed(shared_params), _packed(batch_params)
    if not torch.is_grad_enabled():
        return _tape_forward(state, meta, shared, batch)
    return _ApplySmallTape.apply(state, meta, shared, batch, all_used)


__all__ = [
    "OP_H", "OP_X", "OP_Y", "OP_Z", "OP_S", "OP_T", "OP_RX", "OP_RY", "OP_RZ",
    "OP_PHASESHIFT", "OP_CNOT", "OP_CZ", "OP_SWAP", "OP_RZZ", "OP_CRZ", "OP_CU1",
    "SMALL_TAPE_OP_MAP", "can_use_triton_cz_sequence", "triton_apply_cz_sequence",
    "triton_apply_cz_sequence_density", "triton_apply_small_tape",
]
