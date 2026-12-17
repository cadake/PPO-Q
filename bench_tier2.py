"""Check Tier 2 gates against native CPU complex64 and time Tier 1 / Tier 2."""

import argparse
import io
import json
import math
import os
import time
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from bench_3q_bmm import random_density, random_state
from bench_accuracy_v2 import max_errors, native_density, native_gate, native_reference, run, worst


ROTATIONS = ("rx", "ry", "crx", "cry", "rxx", "ryy", "rzx")
FIXED = ("hadamard", "paulix", "pauliy", "sx", "sxdg",
         "pauliz", "s", "sdg", "t", "tdg", "cz", "cs", "csdg", "ccz")
DIAGONAL = ("rz", "phaseshift", "u1", "rzz", "crz", "cu1")
PERMUTATIONS = ("cnot", "swap")
DIRECT = ("cx_sequence", "ry_rz_pair")
HOTSPOTS = ("ry", "rz", "rx", "cz", "cnot", "swap", "rzz",
            "hadamard", "paulix", "pauliy", "sx", "sxdg",
            "crx", "cry", "rxx", "ryy", "rzx", "MeasureAll", "cx_sequence")
LAYER_SIZES = ((4, 256), (8, 256), (10, 256), (12, 256), (14, 64),
               (14, 256), (16, 64), (18, 16), (19, 16))


def gate_wires(name, n):
    if name == "ccz":
        return [n - 1, 0, 1]
    if name in ("cz", "cs", "csdg", "rzz", "crz", "cu1", "crx", "cry", "rxx", "ryy", "rzx", *PERMUTATIONS):
        return [n - 1, 0]
    return [n // 2]


def ring(n):
    return [(w, (w + 1) % n) for w in range(n)]


def direct_kernels(device):
    kernels, unavailable = {}, {}
    if device.type != "cuda":
        return kernels, dict.fromkeys(DIRECT, "direct Triton kernels require CUDA")
    try:
        module = import_module("torchquantum.functional.triton_tier2_gates")
        # The wrapper module can import successfully even without its runtime.
        import_module("triton")
    except ImportError as exc:
        return kernels, dict.fromkeys(DIRECT, str(exc))
    for name in DIRECT:
        symbol = f"triton_apply_{name}"
        kernel = getattr(module, symbol, None)
        if kernel is None:
            unavailable[name] = f"{module.__name__} has no {symbol}"
        else:
            kernels[name] = kernel
    return kernels, unavailable


class Gate(nn.Module):
    def __init__(self, name, wires, inverse):
        super().__init__()
        self.name = name
        self.wires = wires
        self.inverse = inverse

    def forward(self, state=None, density=None, params=None, upstream=None):
        import torchquantum as tq
        import torchquantum.functional as tqf

        # The vendored CU1 matrix builder assigns [B, 1] to a [B] slice.
        # Assemble the CPU oracle from its single-angle matrices so that the
        # actual batched target gate (including its dispatch) is still tested.
        if self.name == "cu1" and params.size(0) > 1 and os.environ["TQ_COMPLEX_BACKEND"] == "native":
            mat = torch.stack([tqf.cu1_matrix(angle.view(1, 1)) for angle in params])
            if self.inverse:
                mat = mat.mH
            if density is not None:
                return {"density": native_density(density, mat, self.wires)}
            return {"state": native_gate(state, mat, self.wires)}

        def apply(qdev):
            if upstream is not None:
                tqf.ry(qdev, self.wires[0], params=upstream)
            getattr(tqf, self.name)(qdev, self.wires, params=params, inverse=self.inverse)

        if density is not None:
            n = (density.ndim - 1) // 2
            qdev = tq.NoiseDevice(n_wires=n, bsz=density.size(0), device=density.device)
            qdev.densities = density
            # The vendored density wrapper prints the tensor shape per gate.
            with redirect_stdout(io.StringIO()):
                apply(qdev)
            return {"density": qdev.densities}
        qdev = tq.QuantumDevice(n_wires=state.ndim - 1, bsz=state.size(0), device=state.device)
        qdev.set_states(state)
        apply(qdev)
        return {"state": qdev.states}


class DirectGate(nn.Module):
    def __init__(self, name, kernel):
        super().__init__()
        self.name = name
        self.kernel = kernel

    def forward(self, state, ry_angle=None, rz_angle=None):
        import torchquantum as tq
        import torchquantum.functional as tqf

        n = state.ndim - 1
        wire = n // 2
        if os.environ["TQ_TRITON_TIER2"] == "1":
            if self.name == "cx_sequence":
                output = self.kernel(state, ring(n))
            else:
                output = self.kernel(state, ry_angle, rz_angle, wire)
            return {"state": output}
        qdev = tq.QuantumDevice(n_wires=n, bsz=state.size(0), device=state.device)
        qdev.set_states(state)
        if self.name == "cx_sequence":
            for pair in ring(n):
                tqf.cnot(qdev, list(pair))
        else:
            tqf.ry(qdev, wire, params=ry_angle)
            tqf.rz(qdev, wire, params=rz_angle)
        return {"state": qdev.states}


class Measurement(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, state):
        import torchquantum as tq

        n = state.ndim - 1
        qdev = tq.QuantumDevice(n_wires=n, bsz=state.size(0), device=state.device)
        qdev.set_states(state)
        if self.name in ("expval", "expval-subset"):
            wires = list(range(n)) if self.name == "expval" else list(range(n - 1, -1, -2))
            result = tq.expval(qdev, wires, [tq.PauliZ() for _ in wires])
        else:
            mapping = {"c2v": {i: n - 1 - i for i in range(n)}} if self.name == "MeasureAll-mapped" else None
            result = tq.MeasureAll(tq.PauliZ, v_c_reg_mapping=mapping)(qdev)
        return {"z": result}


def gate_cases():
    for suite, names, pure_sizes in ((1, ROTATIONS, (4, 8, 12)), (2, FIXED, (4, 8)),
                                     (2, DIAGONAL, (4, 8, 12)), (3, PERMUTATIONS, (4, 8, 12))):
        for kind, sizes, batch in (("state", pure_sizes, 16), ("density", (3, 4), 8)):
            for n in sizes:
                torch.manual_seed(42 + n)
                initial = random_state(n, batch) if kind == "state" else random_density(n, batch)
                for name in names:
                    orders = [gate_wires(name, n)]
                    if name in PERMUTATIONS and kind == "state":
                        orders = [w for w in ([0, 1], [3, 0], [7, 2]) if max(w) < n]
                    train_gate = name in ROTATIONS + DIAGONAL
                    for wires in orders:
                        for layout in (("shared", "batch") if train_gate else ("upstream",)):
                            angles = torch.randn(1 if layout == "shared" else batch, 1)
                            inputs = {kind: initial, ("params" if train_gate else "upstream"): angles}
                            for inverse in (False, True):
                                meta = dict(suite=suite, case=name, n_wires=n, batch_size=batch,
                                            kind=kind, wires=wires, layout=layout, inverse=inverse)
                                yield meta, Gate(name, wires, inverse), inputs


def accuracy_cases(kernels, unavailable):
    from model.models import PQCLayer

    yield from gate_cases()
    for name in DIRECT:
        if name in unavailable:
            yield dict(suite=3, case=name, status="SKIP", reason=unavailable[name]), None, {}
            continue
        for n in (4, 8, 12):
            torch.manual_seed(42 + n)
            state = random_state(n, 16)
            for layout in (("shared", "batch") if name == "ry_rz_pair" else ("ring",)):
                inputs = {"state": state}
                if name == "ry_rz_pair":
                    size = 1 if layout == "shared" else 16
                    inputs.update(ry_angle=torch.randn(size, 1), rz_angle=torch.randn(size, 1))
                yield (dict(suite=3, case=name, n_wires=n, batch_size=16, layout=layout),
                       DirectGate(name, kernels[name]), inputs)

    for n in (1, 4, 8, 12, 14):
        torch.manual_seed(42 + n)
        inputs = {"state": random_state(n, 16)}
        for name in ("MeasureAll", "MeasureAll-mapped", "expval", "expval-subset"):
            yield dict(suite=4, case=name, n_wires=n, batch_size=16), Measurement(name), inputs

    for n in (4, 8, 12):
        torch.manual_seed(42)
        layer = PQCLayer(n_wires=n, n_blocks=2)
        yield dict(suite=5, case="PQCLayer", n_wires=n, batch_size=32), layer, {"x": torch.randn(32, n)}


def accuracy_suite(device, tol, kernels, unavailable):
    gw = import_module("torchquantum.functional.gate_wrapper")
    print(f"Target {device} (Tier 2), native CPU complex64 reference, max absolute error < {tol:g}")
    print(f"{'Case':<20} {'Q':>2} {'Batch':>5} {'Kind':<7} {'Wires':<7} {'Layout':<8} "
          f"{'Inv':>3} {'Forward max':>12} {'Grad max':>12}  Result")
    rows = []
    for row, model, inputs in accuracy_cases(kernels, unavailable):
        if row.get("status") != "SKIP":
            phase = "reference"
            row["pass"] = False
            try:
                with patch.dict(os.environ, TQ_TRITON_TIER2="0"), native_reference(gw):
                    ref_out, ref_grad = run(model, inputs, "cpu")
                phase = "target"
                out, grad = run(model, inputs, device)
                phase = "comparison"
                row["forward"] = max_errors(ref_out, out)
                row["gradients"] = max_errors(ref_grad, grad)
                errors = [*row["forward"].values(), *row["gradients"].values()]
                row["pass"] = all(e is not None and e < tol for e in errors)
            except Exception as exc:
                row["error"] = f"{phase}: {type(exc).__name__}: {exc}"
            row["status"] = "PASS" if row["pass"] else "FAIL"
        rows.append(row)
        label = f"{row['suite']}/{row['case']}"
        wires = ",".join(map(str, row.get("wires", []))) or "-"
        inverse = int(row["inverse"]) if "inverse" in row else "-"
        print(f"{label:<20} {row.get('n_wires', '-'):>2} {row.get('batch_size', '-'):>5} "
              f"{row.get('kind', '-'):7} {wires:7} {row.get('layout', '-'):8} {inverse:>3} "
              f"{worst(row.get('forward')):>12} {worst(row.get('gradients')):>12}  {row['status']}", flush=True)
        if "error" in row or "reason" in row:
            print(f"  {row.get('error') or row['reason']}", flush=True)
    return rows


def layer_step(n, batch, device):
    from model.models import PQCLayer

    layer = PQCLayer(n_wires=n, n_blocks=2).to(device)
    x = torch.randn(batch, n, device=device)

    def step():
        layer.zero_grad(set_to_none=True)
        layer(x).square().mean().backward()

    return step


def hotspot_step(name, n, batch, device, cx_kernel):
    import torchquantum as tq
    import torchquantum.functional as tqf

    state = random_state(n, batch).to(device).requires_grad_()
    qdev = tq.QuantumDevice(n_wires=n, bsz=1, device=device)
    wires = gate_wires(name, n)
    params = None
    if name in ROTATIONS + DIAGONAL:
        params = torch.randn(batch, 1, device=device, requires_grad=True)
    if name == "MeasureAll":
        measure = tq.MeasureAll(tq.PauliZ)
        probe = torch.randn(batch, n, device=device)
    else:
        probe = torch.randn_like(state)
    pairs = [list(pair) for pair in ring(n)]
    gate = getattr(tqf, name) if name not in ("MeasureAll", "cx_sequence") else None

    def step():
        state.grad = None
        if params is not None:
            params.grad = None
        qdev.set_states(state)
        if name == "MeasureAll":
            output = measure(qdev)
        elif name == "cx_sequence" and cx_kernel is not None:
            output = cx_kernel(qdev.states, pairs)
        else:
            if name == "cx_sequence":
                for pair in pairs:
                    tqf.cnot(qdev, pair)
            else:
                gate(qdev, wires, params=params)
            output = qdev.states
        qdev.states = state
        output.backward(probe)

    return step


def time_case(name, n, batch, device, warmup, iters, cx_kernel):
    torch.manual_seed(42)
    step = (layer_step(n, batch, device) if name == "PQCLayer"
            else hotspot_step(name, n, batch, device, cx_kernel))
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
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return dict(status="OK", ms_per_iter=1000 * elapsed / iters,
                samples_per_sec=batch * iters / elapsed, peak_mem_mb=peak)


def benchmark_suite(args, device, kernels, unavailable):
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device).upper()
    print(f"Forward + backward on {dev_name} ({args.warmup} warmup, {args.iters} timed)")
    print("TQ_COMPLEX_BACKEND=triton, Tier 1 requests TQ_TRITON_TIER2=0, Tier 2 requests 1.")
    if unavailable:
        for name, reason in unavailable.items():
            print(f"  Direct {name} unavailable: {reason}")
    rows = []
    for part, names, sizes in (("A", ("PQCLayer",), LAYER_SIZES),
                               ("B", HOTSPOTS, ((4, 256), (14, 256)))):
        print(f"Part {part}")
        print(f"{'Case':<15} {'Q':>2} {'Batch':>5} {'Tier 1 ms':>10} {'Peak MB':>9} "
              f"{'Tier 2 ms':>10} {'Peak MB':>9} {'Speedup':>9}  Status (T1/T2)")
        for n, batch in sizes:
            for name in names:
                row = dict(part=part, case=name, n_wires=n, batch_size=batch, device=dev_name)
                cells = []
                for tier in ("0", "1"):
                    if name == "cx_sequence" and tier == "1" and name in unavailable:
                        result = dict(status="SKIP", reason=unavailable[name])
                    else:
                        try:
                            with patch.dict(os.environ, TQ_TRITON_TIER2=tier):
                                result = time_case(name, n, batch, device, args.warmup, args.iters,
                                                   kernels.get("cx_sequence") if tier == "1" else None)
                        except Exception as exc:
                            status = "OOM" if "out of memory" in str(exc).lower() else f"ERR:{type(exc).__name__}"
                            result = dict(status=status, error=str(exc))
                    row["tier1" if tier == "0" else "tier2"] = result
                    cells.append(f"{result['ms_per_iter']:10.3f} {result['peak_mem_mb']:9.2f}"
                                 if result["status"] == "OK" else f"{'-':>10} {'-':>9}")
                t1, t2 = row["tier1"], row["tier2"]
                ratio = t1["ms_per_iter"] / t2["ms_per_iter"] if t1["status"] == t2["status"] == "OK" else None
                row["speedup"] = ratio
                rows.append(row)
                speedup = f"{ratio:.2f}x" if ratio is not None else "-"
                print(f"{name:<15} {n:2} {batch:5} {' '.join(cells)} {speedup:>9}  "
                      f"{t1['status']}/{t2['status']}", flush=True)
                for tier, result in enumerate((t1, t2), start=1):
                    if result["status"] != "OK":
                        print(f"  Tier {tier}: {result.get('error') or result['reason']}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("accuracy", "bench", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=Path, help="Write detailed results to JSON")
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be nonnegative and --iters must be positive")

    device = torch.device(args.device)
    report = dict(mode=args.mode, device=str(device), backend="triton", tol=args.tol,
                  warmup=args.warmup, iters=args.iters)
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND="triton", TQ_TRITON_TIER2="1"):
        kernels, unavailable = direct_kernels(device)
        report["unavailable_direct_kernels"] = unavailable
        # Some vendored revisions omit the matrix-table import in u1 and cu1.
        u1 = import_module("torchquantum.functional.u1")
        with patch.object(u1, "mat_dict", getattr(u1, "mat_dict", u1._u1_mat_dict), create=True):
            if args.mode in ("accuracy", "all"):
                report["accuracy"] = accuracy_suite(device, args.tol, kernels, unavailable)
                report["pass"] = all(row["status"] != "FAIL" for row in report["accuracy"])
            if args.mode in ("bench", "all"):
                report["bench"] = benchmark_suite(args, device, kernels, unavailable)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if report.get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
