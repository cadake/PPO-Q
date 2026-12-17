"""Specialized gate adapters. Returning None delegates to the matrix backend."""
from dataclasses import dataclass
from importlib import import_module
from typing import Callable, List, Optional, Tuple

import torch

from . import triton_3q_bmm as three_qubit
from . import triton_tier2_gates as tier2

__all__ = ["TritonGateSpec", "register_triton_gate", "unregister_triton_gate",
           "get_triton_gate_spec", "list_triton_gates", "try_apply_registered_triton_gate",
           "try_registered_bwd_direct"]


@dataclass(frozen=True)
class TritonGateSpec:
    name: str
    aliases: Tuple[str, ...] = ()
    arity: Optional[int] = None
    apply_state: Optional[Callable] = None
    apply_density: Optional[Callable] = None
    bwd_direct: Optional[Callable] = None
    check_eligible: Optional[Callable] = None
    supports_inverse: bool = True
    requires_params: Optional[bool] = None


_gates = {}


def register_triton_gate(name, *, aliases=(), arity=None, apply_state=None, apply_density=None,
                         bwd_direct=None, check_eligible=None, supports_inverse=True,
                         requires_params=None, overwrite=False) -> TritonGateSpec:
    name = name.lower()
    aliases = tuple(alias.lower() for alias in aliases)
    keys = (name, *aliases)
    if len(set(keys)) != len(keys) or not all(keys):
        raise ValueError("gate names and aliases must be distinct and nonempty")
    for key in keys:
        existing = _gates.get(key)
        if existing and (not overwrite or existing.name != name):
            raise ValueError(f"gate name {key!r} already registered by {existing.name!r}")
    spec = TritonGateSpec(name, aliases, arity, apply_state, apply_density, bwd_direct,
                          check_eligible, supports_inverse, requires_params)
    unregister_triton_gate(name)
    _gates.update(dict.fromkeys(keys, spec))
    return spec


def unregister_triton_gate(name: str) -> None:
    spec = get_triton_gate_spec(name)
    if spec is not None:
        for key in (spec.name, *spec.aliases):
            del _gates[key]


def get_triton_gate_spec(name: str) -> Optional[TritonGateSpec]:
    return _gates.get(name.lower())


def list_triton_gates(*, include_aliases: bool = False) -> List[str]:
    return sorted(_gates if include_aliases else {spec.name for spec in _gates.values()})


def _eligible(spec, tensor, is_density, wires, params, inverse):
    return ((spec.arity is None or len(wires) == spec.arity)
            and (not inverse or spec.supports_inverse)
            and (spec.requires_params is None or spec.requires_params == (params is not None))
            and (spec.check_eligible is None or spec.check_eligible(tensor, is_density, wires, params)))


def try_apply_registered_triton_gate(tensor, is_density, name, wires, params, inverse) -> Optional[torch.Tensor]:
    spec = get_triton_gate_spec(name)
    if spec and _eligible(spec, tensor, is_density, wires, params, inverse):
        fn = spec.apply_density if is_density else spec.apply_state
        if fn is not None:
            return fn(tensor, wires, params, inverse)
    return None


def try_registered_bwd_direct(name, state_in, param, grad_out, wires, inverse, need_state_grad) -> Optional[Tuple]:
    spec = get_triton_gate_spec(name)
    if spec and spec.bwd_direct and _eligible(spec, state_in, False, wires, param, inverse):
        return spec.bwd_direct(state_in, param, grad_out, wires, inverse, need_state_grad)
    return None


def _register_builtin(name, arity, family, aliases=()):
    angle = family in ("rot_1q", "rot_2q", "param_diag")
    reversible = family == "reversible_3q"
    module = three_qubit if reversible else tier2

    def eligible(tensor, density, wires, params):
        if reversible:
            check = (three_qubit.can_use_triton_reversible_3q_density if density
                     else three_qubit.can_use_triton_reversible_3q)
        else:
            check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
        return check(tensor, wires) and (not angle or tier2.can_use_triton_tier2_angle(params, tensor))

    def adapter(suffix):
        kernel = f"triton_apply_{family}{suffix}"

        def apply(tensor, wires, params, inverse):
            fn = getattr(module, kernel)
            if reversible:
                return fn(tensor, wires, name)
            if angle:
                return fn(tensor, params, wires[0] if family == "rot_1q" else wires, name, inverse)
            if family in ("fixed_diag", "fixed_1q"):
                return fn(tensor, wires, name, inverse)
            return fn(tensor, wires, inverse)

        return apply

    def backward(state, param, grad, wires, inverse, need_state_grad):
        return tier2.triton_angle_bwd_direct(state, param, grad, wires, name, inverse, need_state_grad)

    register_triton_gate(name, aliases=aliases, arity=arity, apply_state=adapter(""),
                         apply_density=adapter("_density"), check_eligible=eligible,
                         bwd_direct=backward if angle else None, requires_params=angle)


def _register_builtin_gates():
    aliases = {"phaseshift": ("p",), "rzz": ("zz",), "cu1": ("cp", "cphase", "cr"),
               "hadamard": ("h",), "paulix": ("x",), "pauliy": ("y",),
               "rxx": ("xx",), "ryy": ("yy",), "rzx": ("zx",)}
    for name, arity in tier2.FIXED_1Q_ARITY.items():
        _register_builtin(name, arity, "fixed_1q", aliases.get(name, ()))
    for name, arity in tier2.ROT_2Q_ARITY.items():
        _register_builtin(name, arity, "rot_2q", aliases.get(name, ()))
    for name in ("rx", "ry"):
        _register_builtin(name, 1, "rot_1q")
    for name, arity in tier2.PARAM_DIAG_ARITY.items():
        if name != "cphase":
            _register_builtin(name, arity, "param_diag", aliases.get(name, ()))
    for name, arity in tier2.FIXED_DIAG_ARITY.items():
        _register_builtin(name, arity, "fixed_diag", ("z",) if name == "pauliz" else ())
    _register_builtin("cnot", 2, "cnot", ("cx",))
    _register_builtin("swap", 2, "swap")
    _register_builtin("toffoli", 3, "reversible_3q", ("ccx", "ccnot"))
    _register_builtin("cswap", 3, "reversible_3q")


_register_builtin_gates()
# Add a relative module name here. Its module body can call register_triton_gate.
_EXTRA_PLUGIN_MODULES: Tuple[str, ...] = ()
for _module in _EXTRA_PLUGIN_MODULES:
    import_module(_module, __package__)
