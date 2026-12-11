"""Layered configuration for eager gates, deferred execution and replay."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from typing import Optional
import warnings

_UNSET = object()
_FALLBACKS = {"native", "naive", "autograd_3gemm", "autograd_4gemm"}


@dataclass(frozen=True)
class TritonConfig:
    triton_level: int = 2
    fusion: bool = False
    max_fusion_gates: Optional[int] = None
    memory_mode: str = "none"

    def __post_init__(self):
        level = self.triton_level
        if isinstance(level, bool) or not isinstance(level, int) or level not in (0, 1, 2):
            raise ValueError("triton_level must be 0, 1 or 2")
        if not isinstance(self.fusion, bool):
            raise TypeError("fusion must be a bool")
        limit = self.max_fusion_gates
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("max_fusion_gates must be None or a non-negative integer")
        mode = self.memory_mode
        if not isinstance(mode, str) or mode.strip().lower() not in ("none", "checkpoint", "adjoint"):
            raise ValueError("memory_mode must be none, checkpoint or adjoint")
        object.__setattr__(self, "memory_mode", mode.strip().lower())
        if level < 2 and self.fusion:
            warnings.warn("fusion=True requires triton_level=2; disabling fusion.", UserWarning, stacklevel=3)
            object.__setattr__(self, "fusion", False)

    @property
    def effective_fusion(self):
        return self.uses_specialized_gates and self.fusion and (
            self.max_fusion_gates is None or self.max_fusion_gates >= 2
        )

    @property
    def uses_triton(self):
        return self.triton_level >= 1

    @property
    def uses_specialized_gates(self):
        return self.triton_level >= 2


_GLOBAL_OVERRIDES = {}
_CONTEXT_OVERRIDES = ContextVar("tq_triton_overrides", default=None)
_ACTIVE_SNAPSHOT = ContextVar("tq_active_snapshot", default=None)


def _backend():
    return os.environ.get("TQ_COMPLEX_BACKEND", "auto").strip().lower()


def resolve_fallback_complex_backend() -> str:
    backend = _backend()
    return backend if backend in _FALLBACKS else "autograd_4gemm"


def _resolve(global_fields, context_fields, device_fields):
    fields = {**global_fields, **(context_fields or {}), **(device_fields or {})}
    legacy = _backend() in _FALLBACKS
    if "triton_level" not in fields:
        tier2 = os.environ.get("TQ_TRITON_TIER2", "").strip().lower()
        fields["triton_level"] = 0 if legacy else 1 if tier2 in ("0", "false", "no", "off") else 2
    if "fusion" not in fields:
        flag = os.environ.get("TQ_TRITON_FUSION", "").strip().lower()
        fields["fusion"] = not legacy and flag in ("1", "true", "yes", "on")
    if "max_fusion_gates" not in fields:
        limit = os.environ.get("TQ_MAX_FUSION_GATES", "").strip().lower()
        fields["max_fusion_gates"] = None if limit in ("", "none") else int(limit)
    if "memory_mode" not in fields:
        fields["memory_mode"] = os.environ.get("TQ_MEMORY_MODE", "none")
    return TritonConfig(**fields)


def resolve_triton_config(q_device=None) -> TritonConfig:
    snapshot = _ACTIVE_SNAPSHOT.get()
    if snapshot is not None:
        return snapshot
    overrides = q_device.__dict__.get("_tq_triton_overrides") if q_device is not None else None
    return _resolve(_GLOBAL_OVERRIDES, _CONTEXT_OVERRIDES.get(), overrides)


get_triton_config = resolve_triton_config


def _merge(previous, triton_level, fusion, max_fusion_gates, memory_mode):
    fields = dict(previous or {})
    # Store explicit fields independently. A device can raise the effective
    # level even when a lower scope's fusion request cannot run at that level.
    for key, value, omitted in (("triton_level", triton_level, None), ("fusion", fusion, None),
                                ("max_fusion_gates", max_fusion_gates, _UNSET),
                                ("memory_mode", memory_mode, None)):
        if value is not omitted:
            fields[key] = getattr(TritonConfig(**{key: value}), key)
    return fields


def _set_instance_config(instance, triton_level, fusion, max_fusion_gates, memory_mode):
    fields = _merge(instance.__dict__.get("_tq_triton_overrides"), triton_level, fusion,
                    max_fusion_gates, memory_mode)
    cfg = _resolve(_GLOBAL_OVERRIDES, _CONTEXT_OVERRIDES.get(), fields)
    instance.__dict__["_tq_triton_overrides"] = fields or None
    return _ACTIVE_SNAPSHOT.get() or cfg


def set_triton_config(*, triton_level=None, fusion=None, max_fusion_gates=_UNSET, memory_mode=None) -> TritonConfig:
    global _GLOBAL_OVERRIDES
    fields = _merge(_GLOBAL_OVERRIDES, triton_level, fusion, max_fusion_gates, memory_mode)
    cfg = _resolve(fields, _CONTEXT_OVERRIDES.get(), None)
    _GLOBAL_OVERRIDES = fields
    return _ACTIVE_SNAPSHOT.get() or cfg


def reset_triton_config() -> None:
    _GLOBAL_OVERRIDES.clear()


@contextmanager
def triton_config(*, triton_level=None, fusion=None, max_fusion_gates=_UNSET, memory_mode=None):
    fields = _merge(_CONTEXT_OVERRIDES.get(), triton_level, fusion, max_fusion_gates, memory_mode)
    token = _CONTEXT_OVERRIDES.set(fields)
    try:
        yield resolve_triton_config()
    finally:
        _CONTEXT_OVERRIDES.reset(token)


@contextmanager
def activate_config(cfg: TritonConfig):
    token = _ACTIVE_SNAPSHOT.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_SNAPSHOT.reset(token)
