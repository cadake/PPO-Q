import functools
import os
import torch
import numpy as np

from typing import Callable, Union, Optional, List, Dict, TYPE_CHECKING
from ..macro import C_DTYPE, F_DTYPE, ABC, ABC_ARRAY, INV_SQRT2
from ..util.utils import pauli_eigs, diag
from torchpack.utils.logging import logger
from torchquantum.util import normalize_statevector
from . import triton_tier2_gates as tier2
from . import triton_tier3_fusion as tier3
from .triton_3q_bmm import (
    can_use_triton_complex_bmm,
    can_use_triton_reversible_3q,
    can_use_triton_reversible_3q_density,
    triton_apply_reversible_3q,
    triton_apply_reversible_3q_density,
    triton_complex_bmm,
)
from .triton_kernels import (
    is_triton_available,
    triton_apply_unitary_1q,
    triton_apply_unitary_2q,
    triton_apply_unitary_density,
)


def _should_use_triton(tensor: torch.Tensor, wires) -> bool:
    backend = _get_complex_backend()
    if backend not in ("auto", "triton"):
        return False
    if not is_triton_available():
        return False
    return (
        tensor.is_cuda
        and tensor.dtype == torch.complex64
        and tensor.layout == torch.strided
        and len(wires) in (1, 2)
        and (tensor.ndim - 1) <= 30
        and tensor.shape[0] <= 65535
    )


if TYPE_CHECKING:
    from torchquantum.device import QuantumDevice, NoiseDevice
else:
    QuantumDevice = None


def _get_complex_backend() -> str:
    """Resolve complex gate backend from TQ_COMPLEX_BACKEND env var.

    Supported values:
      - 'auto' (default): use 'triton' if available on CUDA/PPU else 'autograd_4gemm'
      - 'triton': fused gate and BMM kernels when supported, with autograd_4gemm fallback
      - 'autograd_4gemm': Tier 0.2 Custom Autograd 4-GEMM real decomposition
      - 'autograd_3gemm': Tier 0.2 Custom Autograd Gauss 3-GEMM real decomposition
      - 'naive': Phase 1 baseline naive autograd real decomposition
      - 'native': PyTorch native complex bmm/einsum (CPU reference / NVIDIA CUDA)
    """
    return os.environ.get("TQ_COMPLEX_BACKEND", "auto").strip().lower()


def _use_triton_tier2() -> bool:
    return (
        _get_complex_backend() in ("auto", "triton")
        and os.environ.get("TQ_TRITON_TIER2", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )


_TIER2_ARITY = {
    "rx": 1, "ry": 1, "cnot": 2, "swap": 2,
    **tier2.PARAM_DIAG_ARITY, **tier2.FIXED_DIAG_ARITY,
}


def _try_apply_triton_tier2(tensor, density, name, wires, params, inverse):
    arity = _TIER2_ARITY.get(name)
    if arity is None or len(wires) != arity or not _use_triton_tier2():
        return None

    eligible = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
    if not eligible(tensor, wires):
        return None

    if name in ("rx", "ry") or name in tier2.PARAM_DIAG_ARITY:
        if not tier2.can_use_triton_tier2_angle(params, tensor):
            return None
        if name in ("rx", "ry"):
            apply = tier2.triton_apply_rot_1q_density if density else tier2.triton_apply_rot_1q
            result = apply(tensor, params, wires[0], name, inverse)
        else:
            apply = tier2.triton_apply_param_diag_density if density else tier2.triton_apply_param_diag
            result = apply(tensor, params, wires, name, inverse)
    elif params is not None:
        return None
    elif name in tier2.FIXED_DIAG_ARITY:
        apply = tier2.triton_apply_fixed_diag_density if density else tier2.triton_apply_fixed_diag
        result = apply(tensor, wires, name, inverse)
    else:
        if name == "cnot":
            apply = tier2.triton_apply_cnot_density if density else tier2.triton_apply_cnot
        else:
            apply = tier2.triton_apply_swap_density if density else tier2.triton_apply_swap
        result = apply(tensor, wires, inverse)

    return result


def _bmm_4gemm(ar, ai, br, bi):
    real = torch.bmm(ar, br) - torch.bmm(ai, bi)
    imag = torch.bmm(ar, bi) + torch.bmm(ai, br)
    return torch.complex(real, imag)


def _bmm_3gemm(ar, ai, br, bi):
    p1 = torch.bmm(ar, br)
    p2 = torch.bmm(ai, bi)
    p3 = torch.bmm(ar + ai, br + bi)
    real = p1 - p2
    imag = p3 - p1 - p2
    return torch.complex(real, imag)


class _ComplexBmmAutograd(torch.autograd.Function):
    """Memory-efficient custom autograd for complex bmm via real bmm (4-GEMM or Gauss 3-GEMM).

    Saves only the original complex inputs (not intermediate real/imag GEMM tensors),
    reducing activation VRAM from ~2.1x back to ~1.0x and skipping grad_a for non-trainable gates.
    """

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, use_3gemm: bool):
        ctx.use_3gemm = use_3gemm
        ctx.a_is_complex = a.is_complex()
        ctx.b_is_complex = b.is_complex()
        ctx.save_for_backward(a, b)

        ar = a.real.contiguous() if ctx.a_is_complex else a.contiguous()
        ai = a.imag.contiguous() if ctx.a_is_complex else torch.zeros_like(ar)
        br = b.real.contiguous() if ctx.b_is_complex else b.contiguous()
        bi = b.imag.contiguous() if ctx.b_is_complex else torch.zeros_like(br)

        if use_3gemm:
            return _bmm_3gemm(ar, ai, br, bi)
        return _bmm_4gemm(ar, ai, br, bi)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_a = None
        grad_b = None

        if not (need_a or need_b):
            return None, None, None

        gr = grad_output.real.contiguous() if grad_output.is_complex() else grad_output.contiguous()
        gi = grad_output.imag.contiguous() if grad_output.is_complex() else torch.zeros_like(gr)

        if need_a:
            # grad_a = grad_output @ b^H = (gr + i gi) @ (br^T - i bi^T)
            br_t = (b.real if ctx.b_is_complex else b).transpose(1, 2).contiguous()
            bi_t = (b.imag if ctx.b_is_complex else torch.zeros_like(b)).transpose(1, 2).contiguous()
            if ctx.use_3gemm:
                q1 = torch.bmm(gr, br_t)
                q2 = torch.bmm(gi, bi_t)
                q3 = torch.bmm(gr + gi, br_t - bi_t)
                gar = q1 + q2
                gai = q3 - q1 + q2
            else:
                gar = torch.bmm(gr, br_t) + torch.bmm(gi, bi_t)
                gai = torch.bmm(gi, br_t) - torch.bmm(gr, bi_t)
            grad_a = torch.complex(gar, gai) if ctx.a_is_complex else gar

        if need_b:
            # grad_b = a^H @ grad_output = (ar^T - i ai^T) @ (gr + i gi)
            ar_t = (a.real if ctx.a_is_complex else a).transpose(1, 2).contiguous()
            ai_t = (a.imag if ctx.a_is_complex else torch.zeros_like(a)).transpose(1, 2).contiguous()
            if ctx.use_3gemm:
                r1 = torch.bmm(ar_t, gr)
                r2 = torch.bmm(ai_t, gi)
                r3 = torch.bmm(ar_t - ai_t, gr + gi)
                gbr = r1 + r2
                gbi = r3 - r1 + r2
            else:
                gbr = torch.bmm(ar_t, gr) + torch.bmm(ai_t, gi)
                gbi = torch.bmm(ar_t, gi) - torch.bmm(ai_t, gr)
            grad_b = torch.complex(gbr, gbi) if ctx.b_is_complex else gbr

        return grad_a, grad_b, None


class _ComplexEinsumAutograd(torch.autograd.Function):
    """Memory-efficient custom autograd for complex binary einsum via real einsum."""

    @staticmethod
    def forward(ctx, eq: str, a: torch.Tensor, b: torch.Tensor, use_3gemm: bool):
        ctx.eq = eq
        ctx.use_3gemm = use_3gemm
        ctx.a_is_complex = a.is_complex()
        ctx.b_is_complex = b.is_complex()
        ctx.save_for_backward(a, b)

        ar = a.real if ctx.a_is_complex else a
        ai = a.imag if ctx.a_is_complex else torch.zeros_like(ar)
        br = b.real if ctx.b_is_complex else b
        bi = b.imag if ctx.b_is_complex else torch.zeros_like(br)

        if use_3gemm:
            p1 = torch.einsum(eq, ar, br)
            p2 = torch.einsum(eq, ai, bi)
            p3 = torch.einsum(eq, ar + ai, br + bi)
            return torch.complex(p1 - p2, p3 - p1 - p2)
        real = torch.einsum(eq, ar, br) - torch.einsum(eq, ai, bi)
        imag = torch.einsum(eq, ar, bi) + torch.einsum(eq, ai, br)
        return torch.complex(real, imag)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        need_a, need_b = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        grad_a = None
        grad_b = None
        if not (need_a or need_b):
            return None, None, None, None

        lhs, rhs = ctx.eq.replace(" ", "").split("->")
        lhs_a, lhs_b = lhs.split(",")
        gr = grad_output.real if grad_output.is_complex() else grad_output
        gi = grad_output.imag if grad_output.is_complex() else torch.zeros_like(gr)

        if need_a:
            eq_a = f"{rhs},{lhs_b}->{lhs_a}"
            br = b.real if ctx.b_is_complex else b
            bi = b.imag if ctx.b_is_complex else torch.zeros_like(br)
            if ctx.use_3gemm:
                q1 = torch.einsum(eq_a, gr, br)
                q2 = torch.einsum(eq_a, gi, bi)
                q3 = torch.einsum(eq_a, gr + gi, br - bi)
                gar, gai = q1 + q2, q3 - q1 + q2
            else:
                gar = torch.einsum(eq_a, gr, br) + torch.einsum(eq_a, gi, bi)
                gai = torch.einsum(eq_a, gi, br) - torch.einsum(eq_a, gr, bi)
            grad_a = torch.complex(gar, gai) if ctx.a_is_complex else gar

        if need_b:
            eq_b = f"{lhs_a},{rhs}->{lhs_b}"
            ar = a.real if ctx.a_is_complex else a
            ai = a.imag if ctx.a_is_complex else torch.zeros_like(ar)
            if ctx.use_3gemm:
                r1 = torch.einsum(eq_b, ar, gr)
                r2 = torch.einsum(eq_b, ai, gi)
                r3 = torch.einsum(eq_b, ar - ai, gr + gi)
                gbr, gbi = r1 + r2, r3 - r1 + r2
            else:
                gbr = torch.einsum(eq_b, ar, gr) + torch.einsum(eq_b, ai, gi)
                gbi = torch.einsum(eq_b, ar, gi) - torch.einsum(eq_b, ai, gr)
            grad_b = torch.complex(gbr, gbi) if ctx.b_is_complex else gbr

        return None, grad_a, grad_b, None


def _complex_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply batched operands using the selected complex backend."""
    if not (a.is_complex() or b.is_complex()):
        return a.bmm(b)
    backend = _get_complex_backend()
    if backend == "native":
        return a.bmm(b)
    if backend == "naive":
        ar, ai = a.real.contiguous(), a.imag.contiguous()
        br, bi = b.real.contiguous(), b.imag.contiguous()
        real = torch.bmm(ar, br) - torch.bmm(ai, bi)
        imag = torch.bmm(ar, bi) + torch.bmm(ai, br)
        return torch.complex(real, imag)
    if backend in ("auto", "triton") and can_use_triton_complex_bmm(a, b):
        return triton_complex_bmm(a, b)
    use_3gemm = backend == "autograd_3gemm"
    return _ComplexBmmAutograd.apply(a, b, use_3gemm)


def _complex_einsum(eq: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex einsum supporting native, naive, autograd_4gemm, and autograd_3gemm."""
    if not (a.is_complex() or b.is_complex()):
        return torch.einsum(eq, a, b)
    backend = _get_complex_backend()
    if backend == "native":
        return torch.einsum(eq, a, b)
    if backend == "naive":
        ar, ai = a.real, a.imag
        br, bi = b.real, b.imag
        real = torch.einsum(eq, ar, br) - torch.einsum(eq, ai, bi)
        imag = torch.einsum(eq, ar, bi) + torch.einsum(eq, ai, br)
        return torch.complex(real, imag)
    use_3gemm = backend == "autograd_3gemm"
    return _ComplexEinsumAutograd.apply(eq, a, b, use_3gemm)


def apply_unitary_einsum(state, mat, wires):
    """Apply the unitary to the statevector using torch.einsum method.

    Args:
        state (torch.Tensor): The statevector.
        mat (torch.Tensor): The unitary matrix of the operation.
        wires (int or List[int]): Which qubit the operation is applied to.

    Returns:
        torch.Tensor: The new statevector.

    """
    device_wires = wires

    # minus one because of batch
    total_wires = len(state.shape) - 1

    if len(mat.shape) > 2:
        is_batch_unitary = True
        bsz = mat.shape[0]
        shape_extension = [bsz]
        # try:
        #     assert state.shape[0] == bsz
        # except AssertionError as err:
        #     logger.exception(f"Batch size of Quantum Device must be the same"
        #                      f" with that of gate unitary matrix")
        #     raise err

    else:
        is_batch_unitary = False
        shape_extension = []

    mat = mat.view(shape_extension + [2] * len(device_wires) * 2)

    mat = mat.type(C_DTYPE).to(state.device)

    # Tensor indices of the quantum state
    state_indices = ABC[:total_wires]

    # Indices of the quantum state affected by this operation
    affected_indices = "".join(ABC_ARRAY[list(device_wires)].tolist())

    # All affected indices will be summed over, so we need the same number
    # of new indices
    new_indices = ABC[total_wires: total_wires + len(device_wires)]

    # The new indices of the state are given by the old ones with the
    # affected indices replaced by the new_indices
    new_state_indices = functools.reduce(
        lambda old_string, idx_pair: old_string.replace(idx_pair[0], idx_pair[1]),
        zip(affected_indices, new_indices),
        state_indices,
    )

    # try:
    #     cannot support too many qubits...
    #     assert ABC[-1] not in state_indices + new_state_indices  \
    #      + new_indices + affected_indices
    # except AssertionError as err:
    #     logger.exception(f"Cannot support too many qubit.")
    #     raise err

    state_indices = ABC[-1] + state_indices
    new_state_indices = ABC[-1] + new_state_indices
    if is_batch_unitary:
        new_indices = ABC[-1] + new_indices

    # We now put together the indices in the notation numpy einsum
    # requires
    einsum_indices = (
        f"{new_indices}{affected_indices}," f"{state_indices}->{new_state_indices}"
    )

    new_state = _complex_einsum(einsum_indices, mat, state)

    return new_state


def apply_unitary_bmm(state, mat, wires):
    """Apply the unitary to the statevector using torch.bmm method.

    Args:
        state (torch.Tensor): The statevector.
        mat (torch.Tensor): The unitary matrix of the operation.
        wires (int or List[int]): Which qubit the operation is applied to.

    Returns:
        torch.Tensor: The new statevector.

    """
    device_wires = wires

    # if len(mat.shape) > 2:
    #         bsz = mat.shape[0]
    #     try:
    #         assert state.shape[0] == bsz
    #     except AssertionError as err:
    #         logger.exception(f"Batch size of Quantum Device must be the same"
    #                          f" with that of gate unitary matrix")
    #         raise err
    mat = mat.type(C_DTYPE).to(state.device)

    if _should_use_triton(state, device_wires):
        if len(device_wires) == 1:
            return triton_apply_unitary_1q(state, mat, device_wires[0])
        return triton_apply_unitary_2q(state, mat, device_wires)

    devices_dims = [w + 1 for w in device_wires]
    permute_to = list(range(state.dim()))
    for d in sorted(devices_dims, reverse=True):
        del permute_to[d]
    permute_to = permute_to[:1] + devices_dims + permute_to[1:]
    permute_back = list(np.argsort(permute_to))
    original_shape = state.shape
    permuted = state.permute(permute_to).reshape([original_shape[0], mat.shape[-1], -1])

    if len(mat.shape) > 2:
        # both matrix and state are in batch mode
        new_state = _complex_bmm(mat, permuted)
    else:
        # matrix no batch, state in batch mode
        bsz = permuted.shape[0]
        expand_shape = [bsz] + list(mat.shape)
        new_state = _complex_bmm(mat.expand(expand_shape), permuted)

    new_state = new_state.view(original_shape).permute(permute_back)

    return new_state


def apply_unitary_density_einsum(density, mat, wires):
    """Compute U rho U^H on the ket and bra axes using the same contraction."""
    n_qubit = (density.ndim - 1) // 2
    ket = apply_unitary_einsum(density, mat, wires)
    return apply_unitary_einsum(ket, mat.conj(), [n_qubit + w for w in wires])


def apply_unitary_density_bmm(density, mat, wires):
    """Apply the unitary to the DensityMatrix using torch.bmm method.
    Args:
        state (torch.Tensor): The statevector.
        mat (torch.Tensor): The unitary matrix of the operation.
        wires (int or List[int]): Which qubit the operation is applied to.
    Returns:
        torch.Tensor: The new statevector.
    """
    device_wires = wires
    n_qubit = density.dim() // 2
    mat = mat.type(C_DTYPE).to(density.device)

    if _should_use_triton(density, device_wires):
        return triton_apply_unitary_density(density, mat, device_wires)

    r"""
    Compute U \rho
    """
    devices_dims = [w + 1 for w in device_wires]
    permute_to = list(range(density.dim()))
    for d in sorted(devices_dims, reverse=True):
        del permute_to[d]
    permute_to = permute_to[:1] + devices_dims + permute_to[1:]
    permute_back = list(np.argsort(permute_to))
    original_shape = density.shape
    permuted = density.permute(permute_to).reshape([original_shape[0], mat.shape[-1], -1])

    if len(mat.shape) > 2:
        # both matrix and state are in batch mode
        new_density = _complex_bmm(mat, permuted)
    else:
        # matrix no batch, state in batch mode
        bsz = permuted.shape[0]
        expand_shape = [bsz] + list(mat.shape)
        new_density = _complex_bmm(mat.expand(expand_shape), permuted)
    new_density = new_density.view(original_shape).permute(permute_back)
    r"""
    Compute \rho U^\dagger 
    """
    matdag = torch.conj(mat).transpose(-1, -2)
    matdag = matdag.type(C_DTYPE).to(density.device)

    devices_dims_dag = [n_qubit + w + 1 for w in device_wires]
    permute_to_dag = list(range(density.dim()))
    for d in sorted(devices_dims_dag, reverse=True):
        del permute_to_dag[d]
    permute_to_dag = permute_to_dag + devices_dims_dag
    permute_back_dag = list(np.argsort(permute_to_dag))
    permuted_dag = new_density.permute(permute_to_dag).reshape([original_shape[0], -1, matdag.shape[-2]])

    if len(matdag.shape) > 2:
        # both matrix and state are in batch mode
        new_density = _complex_bmm(permuted_dag, matdag)
    else:
        # matrix no batch, state in batch mode
        bsz = permuted_dag.shape[0]
        expand_shape = [bsz] + list(matdag.shape)
        new_density = _complex_bmm(permuted_dag, matdag.expand(expand_shape))
    new_density = new_density.view(original_shape).permute(permute_back_dag)
    return new_density


_MATRIX_PARAMS = {"qubitunitary", "qubitunitaryfast", "qubitunitarystrict"}


def _format_gate_params(name, params):
    if params is None:
        return None
    if name in _MATRIX_PARAMS:
        return params.unsqueeze(0) if params.ndim == 2 else params
    if params.ndim < 2:
        return params.reshape(-1, 1)
    return params


def _build_gate_matrix(name, mat, params, n_wires, inverse):
    if callable(mat):
        params = _format_gate_params(name, params)
        if n_wires is not None and name in ("multicnot", "multixcnot", "qft"):
            mat = mat(n_wires)
        elif n_wires is not None and name == "multirz":
            mat = mat(params, n_wires)
        else:
            mat = mat(params)
    return mat.conj().transpose(-1, -2) if inverse else mat


def _apply_gate_direct_tensor(tensor, is_density, name, mat, method, wires, params,
                              n_wires, inverse):
    """Apply one dynamic gate without reading or writing a device buffer."""
    if name == "_fused_cz_sequence":
        apply = tier3.triton_apply_cz_sequence_density if is_density else tier3.triton_apply_cz_sequence
        return apply(tensor, wires)
    if name == "_fused_cx_sequence":
        apply = tier2.triton_apply_cx_sequence_density if is_density else tier2.triton_apply_cx_sequence
        return apply(tensor, wires[::-1] if inverse else wires)
    if name == "_fused_ry_rz_pair":
        apply = tier2.triton_apply_ry_rz_pair_density if is_density else tier2.triton_apply_ry_rz_pair
        return apply(tensor, *params, wires[0], inverse)
    if method == "bmm":
        result = _try_apply_triton_tier2(tensor, is_density, name, wires, params, inverse)
        if result is not None:
            return result
        if name in ("toffoli", "cswap") and _get_complex_backend() in ("auto", "triton"):
            if is_density and can_use_triton_reversible_3q_density(tensor, wires):
                return triton_apply_reversible_3q_density(tensor, wires, name)
            if not is_density and can_use_triton_reversible_3q(tensor, wires):
                return triton_apply_reversible_3q(tensor, wires, name)

    matrix = _build_gate_matrix(name, mat, params, n_wires, inverse)
    assert np.log2(matrix.shape[-1]) == len(wires)
    if method == "einsum":
        apply = apply_unitary_density_einsum if is_density else apply_unitary_einsum
        return apply(tensor, matrix, wires)
    if method == "bmm":
        apply = apply_unitary_density_bmm if is_density else apply_unitary_bmm
        return apply(tensor, matrix, wires)
    return tensor


def gate_wrapper(
        name,
        mat,
        method,
        q_device: QuantumDevice,
        wires,
        params=None,
        n_wires=None,
        static=False,
        parent_graph=None,
        inverse=False,
):
    """Perform the phaseshift gate.

    Args:
        name (str): The name of the operation.
        mat (torch.Tensor): The unitary matrix of the gate.
        method (str): 'bmm' or 'einsum' to compute matrix vector
            multiplication.
        q_device (tq.QuantumDevice): The QuantumDevice.
        wires (Union[List[int], int]): Which qubit(s) to apply the gate.
        params (torch.Tensor, optional): Parameters (if any) of the gate.
            Default to None.
        n_wires (int, optional): Number of qubits the gate is applied to.
            Default to None.
        static (bool, optional): Whether use static mode computation.
            Default to False.
        parent_graph (tq.QuantumGraph, optional): Parent QuantumGraph of
            current operation. Default to None.
        inverse (bool, optional): Whether inverse the gate. Default to False.
        comp_method (bool, optional): Use 'bmm' or 'einsum' method to perform
        matrix vector multiplication. Default to 'bmm'.

    Returns:
        None.

    """
    if params is not None and not isinstance(params, torch.Tensor):
        params = torch.tensor(params, dtype=C_DTYPE if name in _MATRIX_PARAMS else F_DTYPE)
    wires = [wires] if isinstance(wires, int) else wires

    if q_device.record_op:
        q_device.op_history.append(
            {
                "name": name,  # type: ignore
                "wires": np.array(wires).squeeze().tolist(),
                "params": params.squeeze().detach().cpu().numpy().tolist()
                if params is not None
                else None,
                "inverse": inverse,
                "trainable": params.requires_grad if params is not None else False,
            }
        )

    if static:
        # in static mode, the function is not computed immediately, instead,
        # the unitary of a module will be computed and then applied
        parent_graph.add_func(
            name=name,
            wires=wires,
            parent_graph=parent_graph,
            params=_format_gate_params(name, params),
            n_wires=n_wires,
            inverse=inverse,
        )
        return

    from . import fusion_opt, memory_opt

    if fusion_opt.try_enqueue_gate(q_device, name, mat, method, wires, params, n_wires, inverse):
        return
    if memory_opt.try_enqueue_gate(q_device, name, mat, method, wires, params, n_wires, inverse):
        return
    is_density = q_device.device_name == "noisedevice" or hasattr(q_device, "_get_raw_densities")
    if is_density and method == "einsum" and memory_opt._device_mode(q_device) == "none":
        # Milestone 2 validated the matrix but skipped this contraction.
        method = None
    if q_device.__dict__.get("_tq_fusion_buf") is not None:
        # The scheduler has drained every dependency of this gate. Rotations on
        # disjoint wires can still pair with later gates across this boundary.
        memory_opt.apply_after_pending_memory(q_device, name, mat, method, wires, params,
                                              n_wires, inverse)
        return
    tensor = q_device.densities if is_density else q_device.states
    result = _apply_gate_direct_tensor(tensor, is_density, name, mat, method, wires,
                                       params, n_wires, inverse)
    if result is not tensor:
        if is_density:
            q_device.densities = result
        else:
            q_device.states = result
