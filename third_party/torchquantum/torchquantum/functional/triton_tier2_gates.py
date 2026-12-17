"""Direct rotations, permutations and diagonal gates on MSB-first complex64 states."""

from numbers import Integral

import torch
from torch.autograd.function import once_differentiable

from .triton_kernels import _check_wires, _packed, is_triton_available, triton

if triton is not None:
    import triton.language as tl

    from .triton_kernels import _group_indices, _pair_indices

    _ROT_ARGS = ["pair_count", "state_batch_stride", "param_batch_stride", "bit_pos"]
    _ROT2_ARGS = ["pair_count", "state_batch_stride", "param_batch_stride", "bp0", "bp1"]
    _PAIR_ARGS = ["pair_count", "state_batch_stride", "ry_stride", "rz_stride", "bit_pos"]
    _DIAG_ARGS = ["amp_count", "state_batch_stride", "param_batch_stride", "bp0", "bp1"]

    @triton.jit
    def _load_complex(ptr, idx, valid):
        p = ptr + 2 * idx
        return tl.load(p, mask=valid, other=0.0), tl.load(p + 1, mask=valid, other=0.0)

    @triton.jit
    def _store_complex(ptr, idx, valid, re, im):
        p = ptr + 2 * idx
        tl.store(p, re, mask=valid)
        tl.store(p + 1, im, mask=valid)

    @triton.jit
    def _load_pair(ptr, idx0, idx1, valid):
        ar, ai = _load_complex(ptr, idx0, valid)
        br, bi = _load_complex(ptr, idx1, valid)
        return ar, ai, br, bi

    @triton.jit
    def _store_pair(ptr, idx0, idx1, valid, y):
        _store_complex(ptr, idx0, valid, y[0], y[1])
        _store_complex(ptr, idx1, valid, y[2], y[3])

    @triton.jit
    def _rotate(x, c, s, AXIS: tl.constexpr):
        ar, ai, br, bi = x
        if AXIS == 0:  # RX
            return c * ar + s * bi, c * ai - s * br, c * br + s * ai, c * bi - s * ar
        elif AXIS == 1:  # RY
            return c * ar - s * br, c * ai - s * bi, c * br + s * ar, c * bi + s * ai
        else:  # RZ
            return c * ar + s * ai, c * ai - s * ar, c * br - s * bi, c * bi + s * br

    @triton.jit
    def _generator_grad(g, x, AXIS: tl.constexpr):
        # Real inner product of g with (-i/2) P x, at the same point in the circuit.
        ar, ai, br, bi = x
        gr, gi, hr, hi = g
        if AXIS == 0:
            return 0.5 * ((gr * bi - gi * br) + (hr * ai - hi * ar))
        elif AXIS == 1:
            return 0.5 * ((hr * ar + hi * ai) - (gr * br + gi * bi))
        else:
            return 0.5 * ((gr * ai - gi * ar) + (hi * br - hr * bi))

    @triton.jit
    def _half_trig(theta, stride, sign):
        half = 0.5 * sign * tl.load(theta + tl.program_id(1) * stride)
        return tl.cos(half), tl.sin(half)

    @triton.jit
    def _accumulate(ptr, contribution, sign, IS_BATCH_PARAM: tl.constexpr):
        if IS_BATCH_PARAM:
            ptr = ptr + tl.program_id(1)
        tl.atomic_add(ptr, sign * tl.sum(contribution, axis=0), sem="relaxed")

    @triton.jit(do_not_specialize=_ROT_ARGS)
    def _tq_rot_1q_fwd_kernel(state, out, theta, pair_count, state_batch_stride,
                              param_batch_stride, bit_pos, angle_sign, AXIS: tl.constexpr,
                              BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i, j = _pair_indices(pair, state_batch_stride, bit_pos)
        valid = pair < pair_count
        c, s = _half_trig(theta, param_batch_stride, angle_sign)
        x = _load_pair(state, i, j, valid)
        _store_pair(out, i, j, valid, _rotate(x, c, s, AXIS))

    @triton.jit(do_not_specialize=_ROT_ARGS)
    def _tq_rot_1q_bwd_kernel(grad_out, grad_state, theta, state, grad_theta, pair_count,
                              state_batch_stride, param_batch_stride, bit_pos, angle_sign,
                              AXIS: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                              NEED_PARAM_GRAD: tl.constexpr, IS_BATCH_PARAM: tl.constexpr,
                              BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i, j = _pair_indices(pair, state_batch_stride, bit_pos)
        valid = pair < pair_count
        c, s = _half_trig(theta, param_batch_stride, angle_sign)
        dx = _rotate(_load_pair(grad_out, i, j, valid), c, -s, AXIS)
        if NEED_STATE_GRAD:
            _store_pair(grad_state, i, j, valid, dx)
        if NEED_PARAM_GRAD:
            x = _load_pair(state, i, j, valid)
            _accumulate(grad_theta, _generator_grad(dx, x, AXIS), angle_sign, IS_BATCH_PARAM)

    @triton.jit
    def _load_packed_pair(ptr, i, j, valid, ADJACENT: tl.constexpr):
        # Pack both complex amplitudes when the target is the low bit.
        if ADJACENT:
            offsets = ptr + 2 * i[:, None] + tl.arange(0, 4)[None, :]
            x = tl.load(offsets, valid[:, None], other=0.0)
            re, im = tl.split(tl.reshape(x, (i.shape[0], 2, 2)))
            ar, br = tl.split(re)
            ai, bi = tl.split(im)
            return ar, ai, br, bi
        lane = tl.arange(0, 2)[None, :]
        a = tl.load(ptr + 2 * i[:, None] + lane, valid[:, None], other=0.0)
        b = tl.load(ptr + 2 * j[:, None] + lane, valid[:, None], other=0.0)
        ar, ai = tl.split(a)
        br, bi = tl.split(b)
        return ar, ai, br, bi

    @triton.jit
    def _store_packed_pair(ptr, i, j, valid, y, ADJACENT: tl.constexpr):
        if ADJACENT:
            offsets = ptr + 2 * i[:, None] + tl.arange(0, 4)[None, :]
            x = tl.join(tl.join(y[0], y[2]), tl.join(y[1], y[3]))
            tl.store(offsets, tl.reshape(x, (i.shape[0], 4)), valid[:, None])
            return
        lane = tl.arange(0, 2)[None, :]
        tl.store(ptr + 2 * i[:, None] + lane, tl.join(y[0], y[1]), valid[:, None])
        tl.store(ptr + 2 * j[:, None] + lane, tl.join(y[2], y[3]), valid[:, None])

    @triton.jit(do_not_specialize=["pair_count", "state_batch_stride", "bit_pos"])
    def _tq_fixed_1q_kernel(state, out, pair_count, state_batch_stride, bit_pos,
                            OP: tl.constexpr, ADJACENT: tl.constexpr, BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = pair < pair_count
        i, j = _pair_indices(pair, state_batch_stride, bit_pos)
        ar, ai, br, bi = _load_packed_pair(state, i, j, valid, ADJACENT)
        if OP == "hadamard":
            k = 0.7071067811865476
            y = ((ar + br) * k, (ai + bi) * k, (ar - br) * k, (ai - bi) * k)
        elif OP == "paulix":
            y = (br, bi, ar, ai)
        elif OP == "pauliy":
            y = (bi, -br, -ai, ar)
        elif OP == "conj_y":
            y = (-bi, br, ai, -ar)
        else:
            sr, si = (ar + br) * 0.5, (ai + bi) * 0.5
            k = 0.5 if OP == "sx" else -0.5
            dr, di = (ar - br) * k, (ai - bi) * k
            y = (sr - di, si + dr, sr + di, si - dr)
        _store_packed_pair(out, i, j, valid, y, ADJACENT)

    @triton.jit(do_not_specialize=_ROT2_ARGS)
    def _tq_rot_2q_kernel(src, dst, theta, state, grad_theta, pair_count, state_batch_stride,
                          param_batch_stride, bp0, bp1, angle_sign, OP: tl.constexpr,
                          GROUPED: tl.constexpr, ADJACENT: tl.constexpr, BACKWARD: tl.constexpr,
                          STORE_STATE: tl.constexpr, IS_BATCH_PARAM: tl.constexpr,
                          BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = pair < pair_count
        c, s = _half_trig(theta, param_batch_stride, angle_sign)
        if BACKWARD:
            s = -s
        axis: tl.constexpr = 1 if OP == "cry" else 0
        controlled: tl.constexpr = OP == "crx" or OP == "cry"
        if GROUPED:
            # Rotate (00, 01) and (10, 11), swapping the partners for XX and YY.
            i0, j0, i, j = _group_indices(pair, state_batch_stride, bp0, bp1,
                                           tl.minimum(bp0, bp1), tl.maximum(bp0, bp1))
            if OP == "rxx" or OP == "ryy":
                j0, j = j, j0
            sign: tl.constexpr = -1 if OP == "ryy" else 1
            if not controlled or STORE_STATE:
                y0 = _load_packed_pair(src, i0, j0, valid, False)
                if not controlled:
                    y0 = _rotate(y0, c, sign * s, axis)
                if STORE_STATE:
                    _store_packed_pair(dst, i0, j0, valid, y0, False)
            coeff = -1.0 if OP == "rzx" else 1.0
        else:
            i, j = _pair_indices(pair, state_batch_stride, bp1)
            first = (i & (1 << bp0)) != 0
            if OP == "rxx" or OP == "ryy":
                j = j ^ (1 << bp0)
            if controlled:
                coeff = tl.where(first, 1.0, 0.0)
                c = tl.where(first, c, 1.0)
            elif OP == "ryy":
                coeff = tl.where(first, 1.0, -1.0)
            elif OP == "rzx":
                coeff = tl.where(first, -1.0, 1.0)
            else:
                coeff = 1.0
        x = _load_packed_pair(src, i, j, valid, ADJACENT)
        y = _rotate(x, c, coeff * s, axis)
        if STORE_STATE:
            _store_packed_pair(dst, i, j, valid, y, ADJACENT)
        if BACKWARD:
            saved = _load_packed_pair(state, i, j, valid, ADJACENT)
            dt = coeff * _generator_grad(y, saved, axis)
            if GROUPED and not controlled:
                saved0 = _load_packed_pair(state, i0, j0, valid, False)
                dt += sign * _generator_grad(y0, saved0, axis)
            _accumulate(grad_theta, dt, angle_sign, IS_BATCH_PARAM)

    @triton.jit(do_not_specialize=_PAIR_ARGS)
    def _tq_ry_rz_fwd_kernel(state, out, ry, rz, pair_count, state_batch_stride,
                             ry_stride, rz_stride, bit_pos, INVERSE: tl.constexpr,
                             BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i, j = _pair_indices(pair, state_batch_stride, bit_pos)
        valid = pair < pair_count
        cy, sy = _half_trig(ry, ry_stride, 1.0)
        cz, sz = _half_trig(rz, rz_stride, 1.0)
        x = _load_pair(state, i, j, valid)
        if INVERSE:
            y = _rotate(_rotate(x, cz, -sz, 2), cy, -sy, 1)
        else:
            y = _rotate(_rotate(x, cy, sy, 1), cz, sz, 2)
        _store_pair(out, i, j, valid, y)

    @triton.jit(do_not_specialize=_PAIR_ARGS)
    def _tq_ry_rz_bwd_kernel(grad_out, grad_state, ry, rz, state, grad_ry, grad_rz,
                             pair_count, state_batch_stride, ry_stride, rz_stride,
                             bit_pos, INVERSE: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                             NEED_RY: tl.constexpr, NEED_RZ: tl.constexpr, BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i, j = _pair_indices(pair, state_batch_stride, bit_pos)
        valid = pair < pair_count
        cy, sy = _half_trig(ry, ry_stride, 1.0)
        cz, sz = _half_trig(rz, rz_stride, 1.0)
        g = _load_pair(grad_out, i, j, valid)
        x = _load_pair(state, i, j, valid)
        # Both generators commute with their own rotation. Evaluate both
        # derivatives between the gates, using the same amplitude and adjoint.
        if INVERSE:
            mid = _rotate(x, cz, -sz, 2)
            adj = _rotate(g, cy, sy, 1)
            if NEED_STATE_GRAD:
                _store_pair(grad_state, i, j, valid, _rotate(adj, cz, sz, 2))
        else:
            mid = _rotate(x, cy, sy, 1)
            adj = _rotate(g, cz, -sz, 2)
            if NEED_STATE_GRAD:
                _store_pair(grad_state, i, j, valid, _rotate(adj, cy, -sy, 1))
        sign = -1.0 if INVERSE else 1.0
        if NEED_RY:
            ptr_y = grad_ry + tl.program_id(1) * ry_stride
            tl.atomic_add(ptr_y, sign * tl.sum(_generator_grad(adj, mid, 1), 0), sem="relaxed")
        if NEED_RZ:
            ptr_z = grad_rz + tl.program_id(1) * rz_stride
            tl.atomic_add(ptr_z, sign * tl.sum(_generator_grad(adj, mid, 2), 0), sem="relaxed")

    @triton.jit
    def _gather(state, out, src, amp, valid, state_batch_stride):
        base = tl.program_id(1).to(tl.int64) * state_batch_stride
        re, im = _load_complex(state, base + src, valid)
        _store_complex(out, base + amp, valid, re, im)

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "ctrl_bp", "tgt_bp"])
    def _tq_cx_kernel(state, out, amp_count, state_batch_stride, ctrl_bp, tgt_bp,
                      BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = amp ^ (((amp >> ctrl_bp) & 1) << tgt_bp)
        _gather(state, out, src, amp, amp < amp_count, state_batch_stride)

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "bp0", "bp1"])
    def _tq_swap_kernel(state, out, amp_count, state_batch_stride, bp0, bp1,
                        BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        diff = ((amp >> bp0) ^ (amp >> bp1)) & 1
        src = amp ^ (diff << bp0) ^ (diff << bp1)
        _gather(state, out, src, amp, amp < amp_count, state_batch_stride)

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "seq_len"])
    def _tq_cx_sequence_kernel(state, out, ctrl_bps, tgt_bps, amp_count, state_batch_stride,
                               seq_len, REVERSE: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = amp
        for i in range(0, seq_len):
            k = i if REVERSE else (seq_len - 1 - i)
            ctrl = tl.load(ctrl_bps + k)
            tgt = tl.load(tgt_bps + k)
            src = src ^ (((src >> ctrl) & 1) << tgt)
        _gather(state, out, src, amp, amp < amp_count, state_batch_stride)

    @triton.jit(do_not_specialize=["amp_count", "state_batch_stride", "bp0", "bp1", "bp2"])
    def _tq_fixed_diag_kernel(state, out, amp_count, state_batch_stride, bp0, bp1, bp2,
                              GATE_KIND: tl.constexpr, INVERSE: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        idx = tl.program_id(1).to(tl.int64) * state_batch_stride + amp
        re, im = _load_complex(state, idx, amp < amp_count)
        active = (amp >> bp0) & 1
        # _FIXED_KIND orders the single-wire gates before the controlled gates.
        if GATE_KIND >= 5:
            active = active & (amp >> bp1)
        if GATE_KIND == 8:  # CCZ
            active = active & (amp >> bp2)
        if (GATE_KIND == 0 or GATE_KIND == 5) or GATE_KIND == 8:  # Z, CZ, CCZ
            yr, yi = -re, -im
        else:
            s_dagger = GATE_KIND == 2 or GATE_KIND == 7  # Sdg, CSdg
            negative = (s_dagger or GATE_KIND == 4) != INVERSE
            if GATE_KIND == 3 or GATE_KIND == 4:  # T, Tdg
                scale = 0.7071067811865476
                if negative:
                    yr, yi = scale * re + scale * im, scale * im - scale * re
                else:
                    yr, yi = scale * re - scale * im, scale * im + scale * re
            elif negative:
                yr, yi = im, -re
            else:
                yr, yi = -im, re
        _store_complex(out, idx, amp < amp_count, tl.where(active != 0, yr, re),
                       tl.where(active != 0, yi, im))

    @triton.jit
    def _diag_phase(amp, theta, stride, bp0, bp1, angle_sign, OP_KIND: tl.constexpr):
        eff = angle_sign * tl.load(theta + tl.program_id(1) * stride)
        b0 = (amp >> bp0) & 1
        b1 = (amp >> bp1) & 1
        if OP_KIND == 1 or OP_KIND == 4:  # phase shift or controlled phase
            active = b0 != 0
            if OP_KIND == 4:
                active = active & (b1 != 0)
            coeff = tl.where(active, 1.0, 0.0)
            co = tl.where(active, tl.cos(eff), 1.0)
            si = tl.where(active, tl.sin(eff), 0.0)
        else:
            if OP_KIND == 2:  # RZZ
                positive = b0 != b1
            elif OP_KIND == 3:  # CRZ
                positive = b1 != 0
            else:
                positive = b0 != 0
            coeff = tl.where(positive, 0.5, -0.5)
            co = tl.cos(0.5 * eff)
            half_sin = tl.sin(0.5 * eff)
            si = tl.where(positive, half_sin, -half_sin)
            if OP_KIND == 3:
                coeff = tl.where(b0 != 0, coeff, 0.0)
                co = tl.where(b0 != 0, co, 1.0)
                si = tl.where(b0 != 0, si, 0.0)
        return coeff, co, si

    @triton.jit(do_not_specialize=_DIAG_ARGS)
    def _tq_param_diag_fwd_kernel(state, out, theta, amp_count, state_batch_stride,
                                  param_batch_stride, bp0, bp1, angle_sign,
                                  OP_KIND: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        idx = tl.program_id(1).to(tl.int64) * state_batch_stride + amp
        _, co, si = _diag_phase(amp, theta, param_batch_stride, bp0, bp1, angle_sign, OP_KIND)
        re, im = _load_complex(state, idx, amp < amp_count)
        _store_complex(out, idx, amp < amp_count, co * re - si * im, si * re + co * im)

    @triton.jit(do_not_specialize=_DIAG_ARGS)
    def _tq_param_diag_bwd_kernel(grad_out, grad_state, theta, state, grad_theta, amp_count,
                                  state_batch_stride, param_batch_stride, bp0, bp1, angle_sign,
                                  OP_KIND: tl.constexpr, NEED_STATE_GRAD: tl.constexpr,
                                  NEED_PARAM_GRAD: tl.constexpr, IS_BATCH_PARAM: tl.constexpr,
                                  BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        idx = tl.program_id(1).to(tl.int64) * state_batch_stride + amp
        valid = amp < amp_count
        coeff, co, si = _diag_phase(amp, theta, param_batch_stride, bp0, bp1, angle_sign, OP_KIND)
        gr, gi = _load_complex(grad_out, idx, valid)
        dr, di = co * gr + si * gi, co * gi - si * gr
        if NEED_STATE_GRAD:
            _store_complex(grad_state, idx, valid, dr, di)
        if NEED_PARAM_GRAD:
            xr, xi = _load_complex(state, idx, valid)
            _accumulate(grad_theta, coeff * (di * xr - dr * xi), angle_sign, IS_BATCH_PARAM)


FIXED_1Q_ARITY = {"hadamard": 1, "paulix": 1, "pauliy": 1, "sx": 1, "sxdg": 1}
ROT_2Q_ARITY = {"crx": 2, "cry": 2, "rxx": 2, "ryy": 2, "rzx": 2}
FIXED_DIAG_ARITY = {"pauliz": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1,
                    "cz": 2, "cs": 2, "csdg": 2, "ccz": 3}
PARAM_DIAG_ARITY = {"rz": 1, "phaseshift": 1, "u1": 1, "rzz": 2,
                    "crz": 2, "cu1": 2, "cphase": 2}
_FIXED_KIND = {"pauliz": 0, "s": 1, "sdg": 2, "t": 3, "tdg": 4,
               "cz": 5, "cs": 6, "csdg": 7, "ccz": 8}
_PARAM_KIND = {"rz": 0, "phaseshift": 1, "u1": 1, "rzz": 2,
               "crz": 3, "cu1": 4, "cphase": 4}


def _supports_state(state):
    return (
        isinstance(state, torch.Tensor) and state.is_cuda and state.dtype == torch.complex64
        and state.layout == torch.strided and not state.is_nested and 2 <= state.ndim <= 31
        and state.shape[0] <= 65535 and all(s == 2 for s in state.shape[1:])
    )


def _wires(wires, n_qubit, arity=None):
    wires = (wires,) if isinstance(wires, Integral) else tuple(wires)
    if arity is not None and len(wires) != arity:
        raise ValueError(f"gate requires {arity} wire(s)")
    _check_wires(wires, n_qubit)
    return tuple(map(int, wires))


def _can_use(state, wires, density):
    if not is_triton_available() or not _supports_state(state):
        return False
    n = state.ndim - 1
    if density and n % 2:
        return False
    if wires is not None:
        try:
            _wires(wires, n // 2 if density else n)
        except (TypeError, ValueError):
            return False
    return True


def can_use_triton_tier2_state(state, wires=None):
    """Check the state layout and optionally a tuple of distinct logical wires."""
    return _can_use(state, wires, False)


def can_use_triton_tier2_density(density, wires=None):
    """Check paired ket/bra axes and optionally a tuple of distinct ket wires."""
    return _can_use(density, wires, True)


def _n_qubit(state, density=False):
    if not _supports_state(state):
        raise ValueError("expected a strided complex64 CUDA/PPU state with shape "
                         "(B, 2, ..., 2), at most 30 wire dimensions and B <= 65535")
    if triton is None:
        raise RuntimeError("Triton is required for tier 2 gates")
    n = state.ndim - 1
    if density and n % 2:
        raise ValueError("density requires paired ket and bra dimensions")
    return n // 2 if density else n


def _bits(state, wires):
    return tuple(state.ndim - 2 - w for w in wires)


def can_use_triton_tier2_angle(theta, state) -> bool:
    """Check whether theta supplies one real angle or one per batch item."""
    return (
        isinstance(theta, torch.Tensor) and theta.device.type in ("cpu", "cuda")
        and theta.layout == torch.strided and not theta.is_nested
        and not theta.is_complex() and not theta.is_quantized
        and theta.ndim in (0, 1, 2) and (theta.ndim != 2 or theta.shape[1] == 1)
        and isinstance(state, torch.Tensor) and not state.is_nested and state.ndim >= 1
        and theta.numel() in (1, state.shape[0])
    )


def _angle(theta, state):
    # Keep conversion outside the custom Function so PyTorch restores shape,
    # dtype, device and any broadcast/view gradient on the original parameter.
    if not can_use_triton_tier2_angle(theta, state):
        raise ValueError("expected a real scalar or angle tensor of shape (1,), (1,1), (B,) or (B,1)")
    return _packed(theta.reshape(-1).to(device=state.device, dtype=torch.float32))


def _launch(kernel, state, out, divisor, pointers, args, *, block=None, warps=None,
            num_stages=None, **options):
    if state.shape[0]:
        stride = 1 << (state.ndim - 1)
        count = stride // divisor
        default_block, default_warps = (
            (16, 1) if count <= 16 else (64, 2) if count <= 64 else (256, 4)
        )
        block = default_block if block is None else block
        warps = default_warps if warps is None else warps
        if num_stages is not None:
            options["num_stages"] = num_stages
        grid = (triton.cdiv(count, block), state.shape[0])
        with torch.cuda.device(state.device):
            kernel[grid](torch.view_as_real(state), torch.view_as_real(out), *pointers,
                         count, stride, *args, BLOCK=block, num_warps=warps, **options)


def _angle_kernel(rot, backward):
    if rot:
        return _tq_rot_1q_bwd_kernel if backward else _tq_rot_1q_fwd_kernel
    return _tq_param_diag_bwd_kernel if backward else _tq_param_diag_fwd_kernel


def _apply_angle(state, theta, bits, op, sign, *, backward=False, saved_state=None,
                 need_state=True):
    rot = op in ("rx", "ry")
    batch_param = theta.numel() > 1
    args = (int(batch_param), *bits, sign)
    out = torch.empty_like(state) if need_state else None
    grad_theta = torch.zeros_like(theta) if backward else None
    if op in ROT_2Q_ARITY:
        # Four amplitudes per lane reduce indexing and gradient atomics on large batches.
        grouped = state.numel() >= (1 << 22)
        symmetric = op in ("rxx", "ryy")
        # Pair across the larger stride so neighboring lanes access contiguous amplitudes.
        if symmetric and bits[0] > bits[1]:
            args = (int(batch_param), bits[1], bits[0], sign)
        adjacent = not grouped and not symmetric and bits[1] == 0 and state.ndim > 9
        saved = torch.view_as_real(saved_state) if backward else None
        _launch(_tq_rot_2q_kernel, state, out if need_state else state, 4 if grouped else 2,
                (theta, saved, grad_theta), args, OP=op, BACKWARD=backward,
                GROUPED=grouped, ADJACENT=adjacent,
                STORE_STATE=need_state, IS_BATCH_PARAM=batch_param)
        return out, grad_theta
    options = {"AXIS": int(op == "ry")} if rot else {"OP_KIND": _PARAM_KIND[op]}
    pointers = (theta,)
    if backward:
        pointers += (torch.view_as_real(saved_state), grad_theta)
        options.update(NEED_STATE_GRAD=need_state, NEED_PARAM_GRAD=True, IS_BATCH_PARAM=batch_param)
    _launch(_angle_kernel(rot, backward), state, out if need_state else state,
            2 if rot else 1, pointers, args, **options)
    return out, grad_theta


def triton_angle_bwd_direct(state_in, theta, grad_out, wires, op, inverse=False,
                            need_state_grad=True):
    """Apply an angle gate's VJP and restore the original parameter layout."""
    rot = op in ("rx", "ry")
    if rot:
        arity = 1
    elif op in ROT_2Q_ARITY:
        arity = ROT_2Q_ARITY[op]
    else:
        arity = _gate_arity(op, PARAM_DIAG_ARITY)
    wires = _wires(wires, _n_qubit(state_in), arity)
    if (grad_out.shape != state_in.shape or grad_out.dtype != state_in.dtype
            or grad_out.device != state_in.device):
        raise ValueError("grad_out must match the input state")
    bits = _bits(state_in, wires)
    if not rot:
        bits += (0,) * (2 - arity)
    dx, dt = _apply_angle(_packed(grad_out), _angle(theta, state_in), bits, op,
                          -1.0 if inverse else 1.0, backward=True,
                          saved_state=_packed(state_in), need_state=need_state_grad)
    return dx, dt.reshape(theta.shape).to(theta)


class _ApplyAngle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, theta, bits, op, inverse):
        state = _packed(state)
        if theta.requires_grad:
            ctx.save_for_backward(theta, state)
        else:
            ctx.save_for_backward(theta)
        ctx.bits, ctx.op, ctx.sign = bits, op, -1.0 if inverse else 1.0
        out, _ = _apply_angle(state, theta, bits, op, ctx.sign)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        need_state, need_param = ctx.needs_input_grad[:2]
        if not (need_state or need_param):
            return None, None, None, None, None
        theta, *saved = ctx.saved_tensors
        grad_out = _packed(grad_out)
        if need_param:
            dx, dt = _apply_angle(grad_out, theta, ctx.bits, ctx.op, ctx.sign, backward=True,
                                  saved_state=saved[0], need_state=need_state)
        else:
            dx, dt = _apply_angle(grad_out, theta, ctx.bits, ctx.op, -ctx.sign)
        return dx, dt, None, None, None


def _rotation(axis):
    if isinstance(axis, str):
        name = axis.lower()
        if name in ("rx", "x"):
            return "rx"
        if name in ("ry", "y"):
            return "ry"
    elif isinstance(axis, Integral) and not isinstance(axis, bool) and axis in (0, 1):
        return ("rx", "ry")[axis]
    raise ValueError("axis must be 'rx' (0) or 'ry' (1)")


def triton_apply_rot_1q(state, theta, wire, axis, inverse=False):
    """Apply RX or RY directly from a shared or per-sample angle."""
    wires = _wires(wire, _n_qubit(state), 1)
    op = _rotation(axis)
    return _ApplyAngle.apply(state, _angle(theta, state), _bits(state, wires), op, inverse)


def triton_apply_rot_1q_density(density, theta, wire, axis, inverse=False):
    """Apply U rho U^H on paired ket and bra axes."""
    n = _n_qubit(density, density=True)
    (w,) = _wires(wire, n, 1)
    op, theta = _rotation(axis), _angle(theta, density)
    ket = _ApplyAngle.apply(density, theta, _bits(density, (w,)), op, inverse)
    bra_inverse = not inverse if op == "rx" else inverse
    return _ApplyAngle.apply(ket, theta, _bits(ket, (n + w,)), op, bra_inverse)


def _pair_forward(state, ry, rz, bit, inverse):
    out = torch.empty_like(state)
    strides = (int(ry.numel() > 1), int(rz.numel() > 1))
    extra = {"warps": 8, "num_stages": 1} if (1 << (state.ndim - 1)) // 2 >= 65536 else {}
    _launch(_tq_ry_rz_fwd_kernel, state, out, 2, (ry, rz), (*strides, bit),
            INVERSE=inverse, **extra)
    return out


class _ApplyRyRz(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, ry, rz, bit, inverse):
        state = _packed(state)
        if ry.requires_grad or rz.requires_grad:
            ctx.save_for_backward(ry, rz, state)
        else:
            ctx.save_for_backward(ry, rz)
        ctx.bit, ctx.inverse = bit, inverse
        return _pair_forward(state, ry, rz, bit, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        need_state, need_ry, need_rz = ctx.needs_input_grad[:3]
        if not (need_state or need_ry or need_rz):
            return None, None, None, None, None
        ry, rz, *saved = ctx.saved_tensors
        grad_out = _packed(grad_out)
        if not (need_ry or need_rz):
            return _pair_forward(grad_out, ry, rz, ctx.bit, not ctx.inverse), None, None, None, None
        dx = torch.empty_like(grad_out) if need_state else None
        dy = torch.zeros_like(ry) if need_ry else None
        dz = torch.zeros_like(rz) if need_rz else None
        pointers = (ry, rz, torch.view_as_real(saved[0]),
                    dy if need_ry else ry, dz if need_rz else rz)
        args = (int(ry.numel() > 1), int(rz.numel() > 1), ctx.bit)
        extra = {"warps": 2, "num_stages": 2} if (1 << (grad_out.ndim - 1)) // 2 >= 65536 else {}
        _launch(_tq_ry_rz_bwd_kernel, grad_out, dx if need_state else grad_out, 2,
                pointers, args, INVERSE=ctx.inverse, NEED_STATE_GRAD=need_state,
                NEED_RY=need_ry, NEED_RZ=need_rz, **extra)
        return dx, dy, dz, None, None


def triton_ry_rz_pair_bwd_direct(state_in, ry_theta, rz_theta, grad_out, wire, inverse=False,
                                need_state_grad=True, need_ry=True, need_rz=True):
    """Compute the fused pair VJP, restoring each requested angle's shape and dtype."""
    wires = _wires(wire, _n_qubit(state_in), 1)
    (bit,) = _bits(state_in, wires)
    if (grad_out.shape != state_in.shape or grad_out.dtype != state_in.dtype
            or grad_out.device != state_in.device):
        raise ValueError("grad_out must match the input state")
    if not (need_state_grad or need_ry or need_rz):
        return None, None, None
    ry, rz = _angle(ry_theta, state_in), _angle(rz_theta, state_in)
    grad_out = _packed(grad_out)
    if not (need_ry or need_rz):
        return _pair_forward(grad_out, ry, rz, bit, not inverse), None, None
    dx = torch.empty_like(grad_out) if need_state_grad else None
    dy = torch.zeros_like(ry) if need_ry else None
    dz = torch.zeros_like(rz) if need_rz else None
    pointers = (ry, rz, torch.view_as_real(_packed(state_in)),
                dy if need_ry else ry, dz if need_rz else rz)
    args = (int(ry.numel() > 1), int(rz.numel() > 1), bit)
    extra = {"warps": 2, "num_stages": 2} if (1 << (grad_out.ndim - 1)) // 2 >= 65536 else {}
    _launch(_tq_ry_rz_bwd_kernel, grad_out, dx if need_state_grad else grad_out, 2,
            pointers, args, INVERSE=inverse, NEED_STATE_GRAD=need_state_grad,
            NEED_RY=need_ry, NEED_RZ=need_rz, **extra)
    return (dx, dy.reshape(ry_theta.shape).to(ry_theta) if need_ry else None,
            dz.reshape(rz_theta.shape).to(rz_theta) if need_rz else None)


def triton_apply_ry_rz_pair(state, ry_theta, rz_theta, wire, inverse=False):
    """Apply RZ(rz_theta) @ RY(ry_theta), or its adjoint, in one pass."""
    wires = _wires(wire, _n_qubit(state), 1)
    (bit,) = _bits(state, wires)
    return _ApplyRyRz.apply(state, _angle(ry_theta, state), _angle(rz_theta, state), bit, inverse)


def triton_apply_ry_rz_pair_density(density, ry_theta, rz_theta, wire, inverse=False):
    """Conjugating the fused gate on the bra axes negates only its RZ angle."""
    n = _n_qubit(density, density=True)
    (w,) = _wires(wire, n, 1)
    ry, rz = _angle(ry_theta, density), _angle(rz_theta, density)
    ket_bit, bra_bit = _bits(density, (w, n + w))
    ket = _ApplyRyRz.apply(density, ry, rz, ket_bit, inverse)
    return _ApplyRyRz.apply(ket, ry, -rz, bra_bit, inverse)


def _fixed_forward(state, bits, op, inverse):
    out = torch.empty_like(state)
    if op in FIXED_1Q_ARITY or op == "conj_y":
        if inverse and op in ("sx", "sxdg"):
            op = "sxdg" if op == "sx" else "sx"
        _launch(_tq_fixed_1q_kernel, state, out, 2, (), bits, OP=op,
                ADJACENT=bits[0] == 0 and state.ndim > 9)
    elif op == "cnot":
        _launch(_tq_cx_kernel, state, out, 1, (), bits)
    elif op == "swap":
        _launch(_tq_swap_kernel, state, out, 1, (), bits)
    else:
        padded = bits + (0,) * (3 - len(bits))
        _launch(_tq_fixed_diag_kernel, state, out, 1, (), padded,
                GATE_KIND=_FIXED_KIND[op], INVERSE=inverse)
    return out


class _ApplyFixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, bits, op, inverse):
        ctx.bits, ctx.op, ctx.inverse = bits, op, inverse
        return _fixed_forward(_packed(state), bits, op, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        dx = _fixed_forward(_packed(grad_out), ctx.bits, ctx.op, not ctx.inverse)
        return dx, None, None, None


def _fixed_gate(state, wires, op, arity, inverse, density):
    n = _n_qubit(state, density)
    wires = _wires(wires, n, arity)
    out = _ApplyFixed.apply(state, _bits(state, wires), op, inverse)
    if density:
        bra = _bits(state, (n + w for w in wires))
        bra_op = "conj_y" if op == "pauliy" else op
        out = _ApplyFixed.apply(out, bra, bra_op, not inverse)
    return out


def triton_apply_fixed_1q(state, wires, op, inverse=False):
    return _fixed_gate(state, wires, op, _gate_arity(op, FIXED_1Q_ARITY), inverse, False)


def triton_apply_fixed_1q_density(density, wires, op, inverse=False):
    return _fixed_gate(density, wires, op, _gate_arity(op, FIXED_1Q_ARITY), inverse, True)


def triton_apply_cnot(state, wires, inverse=False):
    """Apply CNOT with wires ordered (control, target)."""
    return _fixed_gate(state, wires, "cnot", 2, inverse, False)


def triton_apply_cnot_density(density, wires, inverse=False):
    return _fixed_gate(density, wires, "cnot", 2, inverse, True)


def triton_apply_swap(state, wires, inverse=False):
    return _fixed_gate(state, wires, "swap", 2, inverse, False)


def triton_apply_swap_density(density, wires, inverse=False):
    return _fixed_gate(density, wires, "swap", 2, inverse, True)


def _sequence_forward(state, ctrl, tgt, reverse):
    out = torch.empty_like(state)
    _launch(_tq_cx_sequence_kernel, state, out, 1, (ctrl, tgt), (ctrl.numel(),), REVERSE=reverse)
    return out


class _ApplyCXSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, ctrl, tgt, inverse):
        ctx.save_for_backward(ctrl, tgt)
        ctx.inverse = inverse
        return _sequence_forward(_packed(state), ctrl, tgt, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        ctrl, tgt = ctx.saved_tensors
        return _sequence_forward(_packed(grad_out), ctrl, tgt, not ctx.inverse), None, None, None


def _cx_sequence(state, sequence, inverse, density):
    n = _n_qubit(state, density)
    bits = [_bits(state, _wires(pair, n, 2)) for pair in sequence]
    if not bits:
        return state.clone()
    if density:
        # Ket and bra gates commute, so a single gather covers both sides.
        bits += [(c - n, t - n) for c, t in bits]
    ctrl, tgt = torch.tensor(list(zip(*bits)), dtype=torch.int32, device=state.device).unbind()
    return _ApplyCXSequence.apply(state, ctrl, tgt, inverse)


def triton_apply_cx_sequence(state, sequence, inverse=False):
    """Apply (control, target) pairs in circuit order using one gather."""
    return _cx_sequence(state, sequence, inverse, False)


def triton_apply_cx_sequence_density(density, sequence, inverse=False):
    return _cx_sequence(density, sequence, inverse, True)


def _gate_arity(op, arities):
    if not isinstance(op, str) or op not in arities:
        raise ValueError(f"expected one of {', '.join(arities)}")
    return arities[op]


def triton_apply_fixed_diag(state, wires, op, inverse=False):
    return _fixed_gate(state, wires, op, _gate_arity(op, FIXED_DIAG_ARITY), inverse, False)


def triton_apply_fixed_diag_density(density, wires, op, inverse=False):
    return _fixed_gate(density, wires, op, _gate_arity(op, FIXED_DIAG_ARITY), inverse, True)


def _param_gate(state, theta, wires, op, arity, inverse, density):
    n = _n_qubit(state, density)
    wires = _wires(wires, n, arity)
    theta = _angle(theta, state)
    pad = (0,) * (2 - len(wires))
    out = _ApplyAngle.apply(state, theta, _bits(state, wires) + pad, op, inverse)
    if density:
        bra = _bits(state, (n + w for w in wires))
        out = _ApplyAngle.apply(out, theta, bra + pad, op, inverse if op == "cry" else not inverse)
    return out


def triton_apply_rot_2q(state, theta, wires, op, inverse=False):
    return _param_gate(state, theta, wires, op, _gate_arity(op, ROT_2Q_ARITY), inverse, False)


def triton_apply_rot_2q_density(density, theta, wires, op, inverse=False):
    return _param_gate(density, theta, wires, op, _gate_arity(op, ROT_2Q_ARITY), inverse, True)


def triton_apply_param_diag(state, theta, wires, op, inverse=False):
    return _param_gate(state, theta, wires, op, _gate_arity(op, PARAM_DIAG_ARITY), inverse, False)


def triton_apply_param_diag_density(density, theta, wires, op, inverse=False):
    return _param_gate(density, theta, wires, op, _gate_arity(op, PARAM_DIAG_ARITY), inverse, True)


__all__ = [
    "can_use_triton_tier2_state", "can_use_triton_tier2_density", "can_use_triton_tier2_angle",
    "triton_angle_bwd_direct",
    "triton_ry_rz_pair_bwd_direct",
    "triton_apply_rot_1q", "triton_apply_rot_1q_density",
    "triton_apply_rot_2q", "triton_apply_rot_2q_density",
    "triton_apply_fixed_1q", "triton_apply_fixed_1q_density",
    "triton_apply_ry_rz_pair", "triton_apply_ry_rz_pair_density",
    "triton_apply_cnot", "triton_apply_cnot_density",
    "triton_apply_swap", "triton_apply_swap_density",
    "triton_apply_cx_sequence", "triton_apply_cx_sequence_density",
    "triton_apply_fixed_diag", "triton_apply_fixed_diag_density",
    "triton_apply_param_diag", "triton_apply_param_diag_density",
]
