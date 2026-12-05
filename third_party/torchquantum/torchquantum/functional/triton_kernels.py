"""Fused complex64 gates for TorchQuantum's batch-first, MSB-first layout."""

from numbers import Integral
from typing import Sequence

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


def is_triton_available() -> bool:
    """Return whether Triton is installed and PyTorch has a CUDA/PPU device."""
    return triton is not None and torch.cuda.is_available()


if triton is not None:

    @triton.jit
    def _pair_indices(pair, state_batch_stride, bit_pos):
        stride = 1 << bit_pos
        low = pair & (stride - 1)
        base = ((pair - low) << 1) | low
        # Widen before adding the batch offset or doubling a complex index.
        idx0 = tl.program_id(1).to(tl.int64) * state_batch_stride + base
        return idx0, idx0 + stride

    @triton.jit
    def _group_indices(group, state_batch_stride, bp0, bp1, lo_bp, hi_bp):
        low = group & ((1 << lo_bp) - 1)
        rem = group >> lo_bp
        mid_bits = hi_bp - lo_bp - 1
        mid = rem & ((1 << mid_bits) - 1)
        high = rem >> mid_bits
        base = low | (mid << (lo_bp + 1)) | (high << (hi_bp + 1))
        idx00 = tl.program_id(1).to(tl.int64) * state_batch_stride + base
        idx10 = idx00 + (1 << bp0)
        # Matrix basis order follows the original wire tuple, even if bp0 < bp1.
        return idx00, idx00 + (1 << bp1), idx10, idx10 + (1 << bp1)

    @triton.jit
    def _load_amplitudes(ptr, indices, valid, D: tl.constexpr):
        re = ()
        im = ()
        for k in tl.static_range(D):
            p = ptr + 2 * indices[k]
            re += (tl.load(p, mask=valid, other=0.0),)
            im += (tl.load(p + 1, mask=valid, other=0.0),)
        return re, im

    @triton.jit
    def _store_matvec(mat, out, indices, valid, re, im, D: tl.constexpr,
                      ADJOINT: tl.constexpr):
        # All loops unroll. Each matrix load is scalar and shared by all lanes.
        for r in tl.static_range(D):
            yr = 0.0
            yi = 0.0
            for c in tl.static_range(D):
                if ADJOINT:
                    p = mat + 2 * (c * D + r)
                    mr = tl.load(p)
                    mi = -tl.load(p + 1)
                else:
                    p = mat + 2 * (r * D + c)
                    mr = tl.load(p)
                    mi = tl.load(p + 1)
                yr += mr * re[c] - mi * im[c]
                yi += mr * im[c] + mi * re[c]
            p_out = out + 2 * indices[r]
            tl.store(p_out, yr, mask=valid)
            tl.store(p_out + 1, yi, mask=valid)

    @triton.jit
    def _gate_backward(state, mat, grad_out, grad_state, grad_mat, indices,
                       valid, mat_batch_stride, D: tl.constexpr,
                       NEED_STATE_GRAD: tl.constexpr, NEED_MAT_GRAD: tl.constexpr,
                       IS_BATCH_MAT: tl.constexpr):
        gr, gi = _load_amplitudes(grad_out, indices, valid, D)
        batch = tl.program_id(1)
        if NEED_STATE_GRAD:
            m = mat + 2 * batch * mat_batch_stride
            _store_matvec(m, grad_state, indices, valid, gr, gi, D, True)
        if NEED_MAT_GRAD:
            xr, xi = _load_amplitudes(state, indices, valid, D)
            dm = grad_mat
            if IS_BATCH_MAT:
                dm = grad_mat + batch * (2 * D * D)
            for r in tl.static_range(D):
                for c in tl.static_range(D):
                    # dM[r,c] = sum g[r] * conj(x[c]) over this block.
                    p = dm + 2 * (r * D + c)
                    dr = tl.sum(gr[r] * xr[c] + gi[r] * xi[c], axis=0)
                    di = tl.sum(gi[r] * xr[c] - gr[r] * xi[c], axis=0)
                    tl.atomic_add(p, dr, sem="relaxed")
                    tl.atomic_add(p + 1, di, sem="relaxed")

    @triton.jit(do_not_specialize=["bit_pos"])
    def _tq_1q_fwd_kernel(state, mat, out, pair_count, state_batch_stride,
                          mat_batch_stride, bit_pos, BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        indices = _pair_indices(pair, state_batch_stride, bit_pos)
        valid = pair < pair_count
        re, im = _load_amplitudes(state, indices, valid, 2)
        m = mat + 2 * tl.program_id(1) * mat_batch_stride
        _store_matvec(m, out, indices, valid, re, im, 2, False)

    @triton.jit(do_not_specialize=["bit_pos"])
    def _tq_1q_bwd_kernel(state, mat, grad_out, grad_state, grad_mat, pair_count,
                          state_batch_stride, mat_batch_stride, bit_pos,
                          BLOCK: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                          NEED_MAT_GRAD: tl.constexpr, IS_BATCH_MAT: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        indices = _pair_indices(pair, state_batch_stride, bit_pos)
        _gate_backward(state, mat, grad_out, grad_state, grad_mat, indices,
                       pair < pair_count, mat_batch_stride, 2,
                       NEED_STATE_GRAD, NEED_MAT_GRAD, IS_BATCH_MAT)

    @triton.jit(do_not_specialize=["bp0", "bp1", "lo_bp", "hi_bp"])
    def _tq_2q_fwd_kernel(state, mat, out, group_count, state_batch_stride,
                          mat_batch_stride, bp0, bp1, lo_bp, hi_bp, BLOCK: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        indices = _group_indices(group, state_batch_stride, bp0, bp1, lo_bp, hi_bp)
        valid = group < group_count
        re, im = _load_amplitudes(state, indices, valid, 4)
        m = mat + 2 * tl.program_id(1) * mat_batch_stride
        _store_matvec(m, out, indices, valid, re, im, 4, False)

    @triton.jit(do_not_specialize=["bp0", "bp1", "lo_bp", "hi_bp"])
    def _tq_2q_bwd_kernel(state, mat, grad_out, grad_state, grad_mat, group_count,
                          state_batch_stride, mat_batch_stride, bp0, bp1, lo_bp, hi_bp,
                          BLOCK: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                          NEED_MAT_GRAD: tl.constexpr, IS_BATCH_MAT: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        indices = _group_indices(group, state_batch_stride, bp0, bp1, lo_bp, hi_bp)
        _gate_backward(state, mat, grad_out, grad_state, grad_mat, indices,
                       group < group_count, mat_batch_stride, 4,
                       NEED_STATE_GRAD, NEED_MAT_GRAD, IS_BATCH_MAT)


def _check_wires(wires, n_wires):
    if any(not isinstance(w, Integral) or isinstance(w, bool) for w in wires):
        raise ValueError("wires must be integer indices")
    if any(w < 0 or w >= n_wires for w in wires) or len(set(wires)) != len(wires):
        raise ValueError(f"wires must be distinct and in [0, {n_wires})")


def _check_inputs(state, mat, wires):
    n_wires = state.ndim - 1
    _check_wires(wires, n_wires)
    if any(s != 2 for s in state.shape[1:]):
        raise ValueError("state must have shape (B, 2, ..., 2)")
    # Local indices and bit insertion use signed int32. Batch offsets use int64.
    if n_wires > 30 or state.shape[0] > 65535:
        raise ValueError("Triton gates support at most 30 wire dimensions and 65535 batches")
    if state.dtype != torch.complex64 or not state.is_cuda or state.layout != torch.strided:
        raise ValueError("state must be a strided complex64 CUDA/PPU tensor")
    if mat.dtype != torch.complex64 or mat.device != state.device or mat.layout != torch.strided:
        raise ValueError("mat must be a strided complex64 tensor on the state device")
    d = 1 << len(wires)
    if mat.shape not in ((d, d), (1, d, d), (state.shape[0], d, d)):
        raise ValueError(f"mat must have shape ({d}, {d}), (1, {d}, {d}), or (B, {d}, {d})")
    if triton is None:
        raise RuntimeError("Triton is required for fused TorchQuantum gates")


def _packed(tensor):
    # Resolve lazy conj/neg views BEFORE contiguous() so the output is truly contiguous.
    return tensor.resolve_conj().resolve_neg().contiguous()


def _launch_config(state, mat, bits):
    batch = state.shape[0]
    stride = 1 << (state.ndim - 1)
    dim = mat.shape[-1]
    count = stride // dim
    options = {}
    if count <= 16:
        block, warps = 16, 1
    elif count <= 64:
        block, warps = 64, 2
    elif len(bits) == 1 and count >= 65536:
        block, warps = 1024, 8
        options["num_stages"] = 1
    else:
        block, warps = 256, 4
    mat_stride = dim * dim if mat.ndim == 3 and mat.shape[0] > 1 else 0
    grid = (triton.cdiv(count, block), batch)
    options["BLOCK"] = block
    options["num_warps"] = warps
    return grid, (count, stride, mat_stride, *bits), options


def _forward(state, mat, bits):
    out = torch.empty_like(state)
    if state.shape[0]:
        grid, args, options = _launch_config(state, mat, bits)
        kernel = _tq_1q_fwd_kernel if len(bits) == 1 else _tq_2q_fwd_kernel
        with torch.cuda.device(state.device):
            kernel[grid](
                torch.view_as_real(state.flatten(1)), torch.view_as_real(mat),
                torch.view_as_real(out.flatten(1)), *args, **options,
            )
    return out


def _gate_bits(state, wires):
    bits = tuple(state.ndim - 2 - int(w) for w in wires)
    if len(bits) == 1:
        return bits
    if len(bits) == 2:
        return (*bits, min(bits), max(bits))
    raise ValueError("a fused unitary requires one or two wires")


def _unitary_backward(state, mat, grad_out, bits, need_state, need_mat):
    if not (need_state or need_mat):
        return None, None
    grad_out = _packed(grad_out)
    if not need_mat:
        adjoint = _packed(mat.conj().transpose(-1, -2))
        return _forward(grad_out, adjoint, bits), None

    grad_state = torch.empty_like(state) if need_state else None
    grad_mat = torch.zeros_like(mat)
    if state.shape[0]:
        grid, args, options = _launch_config(state, mat, bits)
        kernel = _tq_1q_bwd_kernel if len(bits) == 1 else _tq_2q_bwd_kernel
        grad_out_real = torch.view_as_real(grad_out.flatten(1))
        grad_state_real = (
            torch.view_as_real(grad_state.flatten(1)) if need_state else grad_out_real
        )
        with torch.cuda.device(state.device):
            kernel[grid](
                torch.view_as_real(state.flatten(1)), torch.view_as_real(mat),
                grad_out_real, grad_state_real, torch.view_as_real(grad_mat), *args,
                NEED_STATE_GRAD=need_state, NEED_MAT_GRAD=True,
                IS_BATCH_MAT=mat.ndim == 3 and mat.shape[0] > 1, **options,
            )
    return grad_state, grad_mat


def triton_unitary_bwd_direct(state_in, mat, grad_out, wires, need_state_grad=True,
                             need_mat_grad=True):
    """Run the fused gate VJP from a reconstructed input state."""
    wires = (wires,) if isinstance(wires, Integral) else tuple(wires)
    _check_inputs(state_in, mat, wires)
    if (grad_out.shape != state_in.shape or grad_out.dtype != state_in.dtype
            or grad_out.device != state_in.device):
        raise ValueError("grad_out must match the input state")
    return _unitary_backward(_packed(state_in) if need_mat_grad else None, _packed(mat),
                             grad_out, _gate_bits(state_in, wires), need_state_grad, need_mat_grad)


class _ApplyUnitary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, mat, wires):
        _check_inputs(state, mat, wires)
        ctx.bits = _gate_bits(state, wires)
        trainable_mat = mat.requires_grad
        ctx.saved_state = trainable_mat
        state, mat = _packed(state), _packed(mat)
        if trainable_mat:
            ctx.save_for_backward(state, mat)
        else:
            ctx.save_for_backward(mat)
        return _forward(state, mat, ctx.bits)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        need_state, need_mat, _ = ctx.needs_input_grad
        if ctx.saved_state:
            state, mat = ctx.saved_tensors
        else:
            state = None
            (mat,) = ctx.saved_tensors
        return (*_unitary_backward(state, mat, grad_out, ctx.bits, need_state, need_mat), None)


def triton_apply_unitary_1q(state: torch.Tensor, mat: torch.Tensor, wire: int) -> torch.Tensor:
    """Apply a shared or per-sample 2x2 gate on one MSB-first wire."""
    return _ApplyUnitary.apply(state, mat, (wire,))


def triton_apply_unitary_2q(
    state: torch.Tensor, mat: torch.Tensor, wires: Sequence[int]
) -> torch.Tensor:
    """Apply a 4x4 gate in the supplied wire order (00, 01, 10, 11)."""
    wires = tuple(wires)
    if len(wires) != 2:
        raise ValueError("a two-qubit gate requires two wires")
    return _ApplyUnitary.apply(state, mat, wires)


def triton_apply_unitary_density(
    density: torch.Tensor, mat: torch.Tensor, wires: Sequence[int]
) -> torch.Tensor:
    """Compute U rho U^H on density axes [batch, ket wires..., bra wires...]."""
    wires = tuple(wires)
    if len(wires) not in (1, 2) or (density.ndim - 1) % 2:
        raise ValueError("density requires paired ket/bra dimensions and one or two wires")
    n_qubit = (density.ndim - 1) // 2
    _check_wires(wires, n_qubit)
    left = _ApplyUnitary.apply(density, mat, wires)
    # Acting on the bra axes uses conj(U)[j,b] for the right factor U^H[b,j].
    return _ApplyUnitary.apply(left, mat.conj(), tuple(int(w) + n_qubit for w in wires))
