"""Verify Tier 3 memory modes against native CPU complex64 and time PQCLayer training."""

import argparse
import gc
import io
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))

from bench_3q_bmm import random_density, random_state
from bench_accuracy_v2 import max_errors, native_reference, run, worst


MEMORY_MODES = ("none", "checkpoint", "adjoint")
SCALING_SIZES = (
    (4, 256), (8, 256), (12, 256), (14, 256), (16, 64), (16, 256),
    (18, 16), (19, 16), (20, 16), (21, 16), (22, 16), (23, 16), (24, 16),
)
# Each tuple specifies the gate, the wires in matrix order, and the number of angles.
UNITARIES = (
    ("hadamard", [2], 0), ("rx", [0], 1), ("ry", [3], 1), ("rz", [1], 1),
    ("u3", [2], 3), ("phaseshift", [0], 1), ("rzz", [3, 1], 1),
    ("crx", [2, 0], 1), ("cry", [1, 3], 1), ("crz", [0, 2], 1),
    ("cnot", [3, 0], 0), ("cz", [2, 1], 0), ("swap", [0, 3], 0),
    ("toffoli", [3, 0, 2], 0), ("cswap", [1, 3, 0], 0),
)


def pure_device(init_state):
    import torchquantum as tq

    qdev = tq.QuantumDevice(n_wires=init_state.ndim - 1, bsz=init_state.size(0),
                            device=init_state.device)
    qdev.set_states(init_state)
    return qdev


class UnitaryCircuit(nn.Module):
    def __init__(self, param_batch, inverse):
        super().__init__()
        self.inverse = inverse
        self.angles = nn.ParameterDict({
            name: nn.Parameter(torch.randn(param_batch, width))
            for name, _, width in UNITARIES if width
        })

    def forward(self, init_state):
        import torchquantum.functional as tqf

        qdev = pure_device(init_state)
        for name, wires, width in UNITARIES:
            params = self.angles[name] if width else None
            getattr(tqf, name)(qdev, wires, params=params, inverse=self.inverse)
        # The same leaf contributes twice, on different wires and across other gates.
        tqf.ry(qdev, 2, params=self.angles["rx"], inverse=self.inverse)
        return {"state": qdev.get_states_1d()}


class NonUnitaryCircuit(nn.Module):
    def __init__(self, wires):
        super().__init__()
        self.wires = wires
        dim = 2 ** len(wires)
        matrix = torch.randn(dim, dim, dtype=torch.complex64)
        # Frobenius norm one guarantees a non-unitary for dim > 1.
        self.matrix = nn.Parameter(matrix / matrix.norm())

    def forward(self, init_state, before, after):
        import torchquantum.functional as tqf

        qdev = pure_device(init_state)
        tqf.rx(qdev, 3, params=before)
        tqf.cnot(qdev, [3, 1])
        # The public qubitunitary builder asserts unitarity. Supply the raw matrix
        # builder to the same gate dispatcher, retaining the qubitunitary op name,
        # differentiable params, and automatic memory-mode segment boundaries.
        tqf.gate_wrapper(name="qubitunitary", mat=tqf.qubitunitaryfast_matrix,
                         method="bmm", q_device=qdev, wires=self.wires, params=self.matrix)
        tqf.ry(qdev, 1, params=after)
        tqf.crz(qdev, [1, 3], params=after)
        return {"state": qdev.get_states_1d()}


class BlockCircuit(nn.Module):
    def __init__(self, mixed, explicit):
        super().__init__()
        self.mixed = mixed
        self.explicit = explicit

    def forward(self, initial, shared, batched):
        import torchquantum as tq
        import torchquantum.functional as tqf

        if self.mixed:
            qdev = tq.NoiseDevice(n_wires=4, bsz=initial.size(0), device=initial.device)
            qdev.densities = initial
        else:
            qdev = pure_device(initial)

        def gates(dev, shared_angle, batch_angles):
            tqf.rx(dev, 0, params=shared_angle)
            tqf.ry(dev, 2, params=batch_angles[:, :1])
            tqf.cnot(dev, [2, 0])
            tqf.rz(dev, 3, params=shared_angle, inverse=True)
            tqf.cz(dev, [3, 1])
            tqf.u3(dev, 1, params=batch_angles)

        # Always execute the CPU oracle directly. Only the target uses the public API.
        if self.explicit and os.environ["TQ_MEMORY_MODE"] != "none":
            tq.checkpoint_block(gates, qdev, shared, batched)
        else:
            gates(qdev, shared, batched)
        if self.mixed:
            return {"density": qdev.densities}
        return {"state": qdev.states}


def accuracy_cases():
    from model.models import PQCLayer

    torch.manual_seed(42)
    for n, blocks in ((4, 2), (8, 2), (12, 2), (8, 8)):
        meta = dict(suite="A", case="PQCLayer", n_wires=n, batch_size=16, n_blocks=blocks)
        yield meta, PQCLayer(n_wires=n, n_blocks=blocks), {"x": torch.randn(16, n)}

    n, batch = 4, 16
    state = random_state(n, batch)
    for layout, size in (("shared", 1), ("batch", batch)):
        for inverse in (False, True):
            meta = dict(suite="B", case="unitaries", layout=layout, inverse=inverse,
                        n_wires=n, batch_size=batch)
            yield meta, UnitaryCircuit(size, inverse), {"init_state": state}

    for wires in ([1], [3, 1]):
        meta = dict(suite="C", case="qubitunitary", wires=wires, n_wires=n, batch_size=batch)
        yield meta, NonUnitaryCircuit(wires), {
            "init_state": state, "before": torch.randn(1, 1), "after": torch.randn(batch, 1),
        }

    batch = 8
    for suite, mixed in (("D", True), ("E", False), ("E", True)):
        meta = dict(suite=suite, case="NoiseDevice" if mixed else "QuantumDevice",
                    n_wires=n, batch_size=batch)
        initial = random_density(n, batch) if mixed else random_state(n, batch)
        yield meta, BlockCircuit(mixed, explicit=suite == "E"), {
            "initial": initial, "shared": torch.randn(1, 1), "batched": torch.randn(batch, 3),
        }


def run_target(model, inputs, device, row):
    if not isinstance(model, BlockCircuit):
        return run(model, inputs, device)

    # Record the unflattened output's autograd node before run() detaches it.
    # D and E should each use the same checkpoint backward under either mode.
    def record_node(module, args, outputs):
        tensor, = outputs.values()
        row["backward_node"] = tensor.grad_fn.name() if tensor.grad_fn is not None else None

    with model.register_forward_hook(record_node):
        return run(model, inputs, device)


def accuracy_suite(device, tol):
    gw = import_module("torchquantum.functional.gate_wrapper")
    rows = []
    print(f"Accuracy on {device} against native CPU complex64 (max absolute error < {tol:g})")
    print(f"{'Case':<34} {'Q':>2} {'Batch':>5} {'Mode':<10} {'Forward max':>12} {'Grad max':>12}  Status")
    for meta, model, inputs in accuracy_cases():
        reference_error = None
        try:
            with patch.dict(os.environ, TQ_MEMORY_MODE="none", TQ_TRITON_TIER2="0"), native_reference(gw):
                with redirect_stdout(io.StringIO()):  # NoiseDevice prints one shape per gate.
                    ref_out, ref_grad = run(model, inputs, "cpu")
        except Exception as exc:
            reference_error = f"reference: {type(exc).__name__}: {exc}"

        checkpoint_node = None
        for mode in MEMORY_MODES[1:]:
            row = dict(meta, memory_mode=mode, status="FAIL")
            if reference_error:
                row["error"] = reference_error
            else:
                try:
                    with patch.dict(os.environ, TQ_MEMORY_MODE=mode), redirect_stdout(io.StringIO()):
                        out, grad = run_target(model, inputs, device, row)
                    row["forward"] = max_errors(ref_out, out)
                    row["gradients"] = max_errors(ref_grad, grad)
                    if "backward_node" in row:
                        if mode == "checkpoint":
                            checkpoint_node = row["backward_node"]
                        elif row["backward_node"] != checkpoint_node:
                            raise AssertionError(f"expected checkpoint backward {checkpoint_node}, "
                                                 f"got {row['backward_node']}")
                    errors = [*row["forward"].values(), *row["gradients"].values()]
                    if all(e is not None and e < tol for e in errors):
                        row["status"] = "PASS"
                except Exception as exc:
                    row["error"] = f"target: {type(exc).__name__}: {exc}"
            row["pass"] = row["status"] == "PASS"
            rows.append(row)
            label = f"{meta['suite']}/{meta['case']}"
            if "n_blocks" in meta:
                label += f" blocks={meta['n_blocks']}"
            if "layout" in meta:
                label += f" {meta['layout']} inverse={int(meta['inverse'])}"
            if "wires" in meta:
                label += f" {meta['wires']}"
            print(f"{label:<34} {meta['n_wires']:2} {meta['batch_size']:5} {mode:<10} "
                  f"{worst(row.get('forward')):>12} {worst(row.get('gradients')):>12}  {row['status']}",
                  flush=True)
            if "error" in row:
                print(f"  {row['error']}", flush=True)
    return rows


def time_layer(n, batch, device, warmup, iters):
    from model.models import PQCLayer

    torch.manual_seed(42)
    layer = PQCLayer(n_wires=n, n_blocks=2).to(device)
    x = torch.randn(batch, n, device=device)

    def step():
        layer.zero_grad(set_to_none=True)
        out = layer(x)
        loss = out.sum()
        loss.backward()

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(iters):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency = (time.perf_counter() - start) * 1000 / iters
    alloc = reserved = None
    if device.type == "cuda":
        alloc = torch.cuda.max_memory_allocated(device) / 2**20
        reserved = torch.cuda.max_memory_reserved(device) / 2**20
    return dict(status="OK", latency_ms=latency, peak_alloc_mb=alloc, peak_reserved_mb=reserved)


def benchmark_row(n, batch, mode, device, warmup, iters):
    row = dict(n_wires=n, n_blocks=2, batch_size=batch, device=str(device), memory_mode=mode,
               warmup=warmup, iters=iters, latency_ms=None, peak_alloc_mb=None, peak_reserved_mb=None)
    try:
        with patch.dict(os.environ, TQ_MEMORY_MODE=mode):
            row.update(time_layer(n, batch, device, warmup, iters))
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="OOM", error=str(exc))
    except RuntimeError as exc:
        status = "OOM" if "out of memory" in str(exc).lower() else "FAIL"
        row.update(status=status, error=str(exc))
    except Exception as exc:
        row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    # The exception traceback owns the failed step's tensors until the except
    # clause exits. Drop cycles and release cached CUDA blocks between modes.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def benchmark_table(sizes, device, *, sanity=False):
    rows = []
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"PQCLayer forward + backward on {device}, peak memory in MiB")
    print(f"{'Q':>2} {'Batch':>5} {'Mode':<10} {'Latency ms':>12} {'Peak alloc':>12} "
          f"{'Peak reserved':>14}  Status")
    for n, batch in sizes:
        warmup, iters = (1, 1) if sanity else ((3, 10) if n <= 19 else (1, 3))
        for mode in MEMORY_MODES:
            row = benchmark_row(n, batch, mode, device, warmup, iters)
            rows.append(row)
            cells = ["-" if row[key] is None else f"{row[key]:.3f}"
                     for key in ("latency_ms", "peak_alloc_mb", "peak_reserved_mb")]
            print(f"{n:2} {batch:5} {mode:<10} {cells[0]:>12} {cells[1]:>12} {cells[2]:>14}  "
                  f"{row['status']}", flush=True)
            if "error" in row:
                print(f"  {row['error']}", flush=True)
    return rows


def vram_sanity():
    if not torch.cuda.is_available():
        print("VRAM ordering: SKIP (CUDA unavailable)")
        return dict(status="SKIP", reason="CUDA unavailable")
    rows = benchmark_table([(12, 64)], torch.device("cuda"), sanity=True)
    peaks = {r["memory_mode"]: r["peak_alloc_mb"] for r in rows}
    passed = (all(r["status"] == "OK" for r in rows)
              and peaks["adjoint"] < peaks["checkpoint"] < peaks["none"])
    status = "PASS" if passed else "FAIL"
    print(f"VRAM ordering (peak allocated, adjoint < checkpoint < none): {status}", flush=True)
    return dict(status=status, measurements=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("accuracy", "scaling", "all"), default="all")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--json", type=Path, help="Write per-tensor errors and benchmark rows to JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-wires", type=int, default=24, help="Upper wire count for the scaling sweep")
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")
    if args.max_wires < 1:
        parser.error("--max-wires must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")

    device = torch.device(args.device)
    report = dict(mode=args.mode, device=str(device), backend="triton", tier2=1, tol=args.tol,
                  max_wires=args.max_wires)
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND="triton", TQ_TRITON_TIER2="1", TQ_MEMORY_MODE="none"):
        import torchquantum as tq
        from torchquantum.functional.triton_kernels import is_triton_available

        report["triton_available"] = is_triton_available()
        if not report["triton_available"] and torch.cuda.is_available():
            print("Triton unavailable; CUDA measurements use TorchQuantum's PyTorch fallback.", flush=True)
        api_available = callable(getattr(tq, "checkpoint_block", None))
        report["checkpoint_block_available"] = api_available
        passed = api_available
        if not api_available:
            print("This TorchQuantum build lacks tq.checkpoint_block. Rows show the requested "
                  "memory modes; Tier 3 support is unverified.", flush=True)
        if args.mode in ("accuracy", "all"):
            report["accuracy"] = accuracy_suite(device, args.tol)
            report["vram_sanity"] = vram_sanity()
            passed &= all(row["pass"] for row in report["accuracy"])
            passed &= report["vram_sanity"]["status"] != "FAIL"
        if args.mode in ("scaling", "all"):
            sizes = [(n, b) for n, b in SCALING_SIZES if n <= args.max_wires]
            report["scaling"] = benchmark_table(sizes, device)
            passed &= all(row["status"] in ("OK", "OOM") for row in report["scaling"])
    report["pass"] = passed
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
