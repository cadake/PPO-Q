"""Check Tier 3 fusion against native CPU complex64 and measure its PQCLayer speedup."""

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))

from bench_3q_bmm import random_density, random_state
from bench_accuracy_v2 import max_errors, native_reference, run, worst


SMALL_SIZES = ((1, 16), (2, 8), (3, 16), (4, 32), (6, 16), (8, 16), (2, 1))
SMALL_LAYERS = ((2, 3, 8), (3, 2, 64), (4, 1, 64), (4, 2, 256), (8, 2, 32))
# Workload, wires, blocks, rollout batch, training batch
RL = (
    ("MountainCar(C)", 2, 3, 1, 8),
    ("MountainCar", 2, 3, 16, 64),
    ("Pendulum", 3, 2, 4, 64),
    ("Acrobot/LunarLander/BipedalWalker", 4, 1, 16, 64),
    ("CartPole", 4, 1, 8, 256),
)
CURVE = ((4, 256), (6, 256), (8, 256), (10, 256), (12, 256), (14, 256),
         (16, 64), (18, 16), (19, 16), (20, 16), (22, 16), (24, 16))


def ring(n):
    return [(w, (w + 1) % n) for w in range(n)]


def make_device(initial, n, mixed=False):
    import torchquantum as tq

    kwargs = dict(n_wires=n, bsz=initial.size(0), device=initial.device)
    if mixed:
        dev = tq.NoiseDevice(**kwargs)
        dev.densities = initial
    else:
        dev = tq.QuantumDevice(**kwargs)
        dev.set_states(initial)
    return dev


FUSION_MODULE = "torchquantum.functional.triton_tier3_fusion"
CZ_KERNELS = ("triton_apply_cz_sequence", "triton_apply_cz_sequence_density")


class CZRing(nn.Module):
    def __init__(self, n, mixed, kernel):
        super().__init__()
        self.n, self.mixed, self.kernel = n, mixed, kernel

    def forward(self, state_0):
        import torchquantum.functional as tqf

        pairs = ring(self.n)
        if os.environ["TQ_TRITON_FUSION"] == "1":
            result = self.kernel(state_0, pairs)
        else:
            dev = make_device(state_0, self.n, self.mixed)
            for pair in pairs:
                tqf.cz(dev, list(pair))
            result = dev.densities if self.mixed else dev.states
        return {"density" if self.mixed else "state": result}


# In this order diagonal gates are separated by rotations or permutations.
TAPE = ("hadamard", "s", "rx", "cnot", "pauliy", "rz", "swap", "tdg", "ry",
        "cz", "u1", "paulix", "crz", "sdg", "rzz", "t", "phaseshift", "cu1",
        "pauliz", "cphase")
TWO_WIRE = {"cnot", "cz", "swap", "rzz", "crz", "cu1", "cphase"}
ANGLED = {"rx", "ry", "rz", "phaseshift", "u1", "rzz", "crz", "cu1", "cphase"}


class GateTape(nn.Module):
    def __init__(self, n, variant, boundaries=False):
        super().__init__()
        self.n, self.variant, self.boundaries = n, variant, boundaries
        if boundaries:
            matrix = torch.linalg.qr(torch.randn(2, 2, dtype=torch.complex64)).Q.contiguous()
            self.unitary = nn.Parameter(matrix)

    def forward(self, state_0, shared, batched):
        import torchquantum.functional as tqf

        dev = make_device(state_0, self.n)
        for i, name in enumerate(TAPE):
            w = i % self.n
            if name in TWO_WIRE and self.n == 1:
                continue
            wires = [w, (w + 1) % self.n] if name in TWO_WIRE else w
            # Swap both parameter layout and inversion in the second circuit.
            inverse = bool((i + self.variant) % 2)
            angle = batched if (i // 2 + self.variant) % 2 else shared
            getattr(tqf, name)(dev, wires, params=angle if name in ANGLED else None,
                               inverse=inverse)
            if self.boundaries:
                if i == 3:
                    tqf.u3(dev, w, params=torch.cat((batched, -batched, batched * 0.5), dim=1))
                elif i == 7:
                    tqf.crx(dev, [2, 0], params=shared)
                elif i == 11:
                    tqf.qubitunitary(dev, w, params=self.unitary)
                elif i == 15:
                    tqf.toffoli(dev, [1, 0, 2])
        return {"state": dev.states}


class LazyCircuit(nn.Module):
    def __init__(self, n, mixed=False):
        super().__init__()
        self.n, self.mixed = n, mixed

    def forward(self, state_0, shared, batched):
        import torchquantum.functional as tqf

        dev = make_device(state_0, self.n, self.mixed)

        if self.mixed:
            for pair in ring(self.n):
                tqf.cz(dev, list(pair))
        for w in range(self.n - 1):
            tqf.cnot(dev, [w, w + 1])
        if not self.mixed:
            for pair in ring(self.n):
                tqf.cz(dev, list(pair))
        for w in range(self.n):
            tqf.ry(dev, w, params=shared)
            tqf.rz(dev, w, params=batched, inverse=True)
            tqf.rz(dev, w, params=shared)
            tqf.ry(dev, w, params=batched, inverse=True)
        if self.mixed:
            tqf.u3(dev, 1, params=torch.cat((batched, shared.expand_as(batched), -batched), dim=1))
            return {"density": dev.densities}
        return {"state": dev.states}


def circuit_inputs(n, b, mixed=False):
    initial = random_density(n, b) if mixed else random_state(n, b)
    # run() creates independent trainable leaves, including the initial state.
    return dict(state_0=initial, shared=torch.randn(1, 1), batched=torch.randn(b, 1))


def accuracy_cases(kernels, unavailable):
    from model.models import PQCLayer

    torch.manual_seed(42)
    for mixed, sizes in ((False, (3, 4, 8)), (True, (3, 4))):
        name = "triton_apply_cz_sequence" + ("_density" if mixed else "")
        for n in sizes:
            b = 8 if mixed else 16
            meta = dict(suite="A", case=name, n_wires=n, batch_size=b)
            if unavailable:
                meta.update(status="SKIP", reason=unavailable)
            elif kernels[name] is None:
                meta.update(status="FAIL", error=f"Missing {name} in TorchQuantum")
            initial = random_density(n, b) if mixed else random_state(n, b)
            yield meta, CZRing(n, mixed, kernels.get(name)), {"state_0": initial}, ("none",)

    for n, b in SMALL_SIZES:
        inputs = circuit_inputs(n, b)
        for variant in (0, 1):
            yield (dict(suite="B", case=f"gate tape {variant + 1}", n_wires=n, batch_size=b),
                   GateTape(n, variant), inputs, ("none",))
    yield (dict(suite="B", case="flush and restart", n_wires=3, batch_size=16),
           GateTape(3, 0, boundaries=True), circuit_inputs(3, 16), ("none",))

    for n, blocks, b in (*SMALL_LAYERS, (2, 3, 1), (10, 2, 16), (12, 2, 16)):
        suite, modes = ("B", ("none",)) if n <= 8 else ("C", ("none", "checkpoint", "adjoint"))
        yield (dict(suite=suite, case="PQCLayer", n_wires=n, batch_size=b, n_blocks=blocks),
               PQCLayer(n_wires=n, n_blocks=blocks), {"x": torch.randn(b, n)}, modes)
    yield (dict(suite="C", case="chain/ring/rotations", n_wires=10, batch_size=8),
           LazyCircuit(10), circuit_inputs(10, 8), ("none",))
    yield (dict(suite="D", case="NoiseDevice", n_wires=4, batch_size=8),
           LazyCircuit(4, mixed=True), circuit_inputs(4, 8, mixed=True), ("none", "checkpoint"))


@torch.no_grad()
def rollout(model, inputs, device):
    layer = copy.deepcopy(model).to(device)
    outputs = layer(**{k: v.to(device) for k, v in inputs.items()})
    if isinstance(outputs, torch.Tensor):
        outputs = {"z": outputs}
    return {k: v.cpu() for k, v in outputs.items()}


def tape_launches(model, fusion):
    # Count real fused forwards outside the timing loop. An eager-only dispatch
    # can otherwise produce exactly the same values and gradients.
    if fusion is not None and isinstance(model, GateTape):
        return patch.object(fusion, "_tape_forward", wraps=fusion._tape_forward)
    return nullcontext(None)


def accuracy_suite(device, tol, kernels, unavailable, fusion):
    gw = import_module("torchquantum.functional.gate_wrapper")
    rows = []
    print(f"Accuracy against native CPU complex64, max absolute error < {tol:g}")
    print(f"{'Suite/case':<34} {'Q':>2} {'Batch':>5} {'Blk':>3} {'Memory':<10} "
          f"{'Forward':>10} {'Gradients':>10} {'No-grad':>10}  Status")
    for meta, model, inputs, modes in accuracy_cases(kernels, unavailable):
        if "status" not in meta:
            try:
                with patch.dict(os.environ, TQ_TRITON_TIER2="0", TQ_TRITON_FUSION="0",
                                TQ_MEMORY_MODE="none"), native_reference(gw):
                    ref_out, ref_grad = run(model, inputs, "cpu")
            except Exception as exc:
                meta.update(status="FAIL", error=f"reference: {type(exc).__name__}: {exc}")
        for mode in modes:
            row = dict(meta, memory_mode=mode)
            if "status" not in row:
                try:
                    with patch.dict(os.environ, TQ_MEMORY_MODE=mode):
                        with tape_launches(model, fusion) as counter:
                            out, grad = run(model, inputs, device)
                        if counter is not None:
                            row["train_tape_launches"] = counter.call_count
                        row["forward"] = max_errors(ref_out, out)
                        row["gradients"] = max_errors(ref_grad, grad)
                        checks = [row["forward"], row["gradients"]]
                        if row["suite"] == "B":
                            with tape_launches(model, fusion) as counter:
                                result = rollout(model, inputs, device)
                            if counter is not None:
                                row["rollout_tape_launches"] = counter.call_count
                                expected = 5 if model.boundaries else 1
                                counts = (row["train_tape_launches"], row["rollout_tape_launches"])
                                if counts != (expected, expected):
                                    raise AssertionError(f"expected {expected} fused tape forwards per pass, "
                                                         f"observed train/rollout {counts}")
                            row["no_grad"] = max_errors(ref_out, result)
                            row["no_grad_vs_train"] = max_errors(out, result)
                            checks.extend((row["no_grad"], row["no_grad_vs_train"]))
                    passed = all(e is not None and e < tol for check in checks for e in check.values())
                    row["status"] = "PASS" if passed else "FAIL"
                except Exception as exc:
                    row.update(status="FAIL", error=f"target: {type(exc).__name__}: {exc}")
            rows.append(row)
            label = f"{row['suite']}/{row['case']}"
            print(f"{label:<34} {row['n_wires']:2} {row['batch_size']:5} {row.get('n_blocks', '-'):>3} "
                  f"{mode:<10} {worst(row.get('forward')):>10} {worst(row.get('gradients')):>10} "
                  f"{worst(row.get('no_grad')):>10}  {row['status']}", flush=True)
            if "reason" in row or "error" in row:
                print("  " + (row.get("reason") or row["error"]))
    return rows


def time_layer(n, blocks, b, training, device, warmup, iters):
    from model.models import PQCLayer

    torch.manual_seed(42)
    layer = PQCLayer(n_wires=n, n_blocks=blocks).to(device)
    x = torch.randn(b, n, device=device)

    def step():
        if training:
            layer.zero_grad(set_to_none=True)
            layer(x).square().mean().backward()
        else:
            layer(x)

    with torch.set_grad_enabled(training):
        for _ in range(warmup):
            step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    return elapsed * 1000 / iters, torch.cuda.max_memory_allocated(device) / 2**20


def scaling_cases():
    for label, n, blocks, rollout_b, train_b in RL:
        yield 1, label, n, blocks, rollout_b, False, "none"
        yield 1, label, n, blocks, train_b, True, "none"
    for n, b in CURVE:
        yield 2, "PQCLayer", n, 2, b, True, "none" if n <= 19 else "adjoint"


def scaling_suite(device, unavailable, missing):
    rows = []
    for part, label, n, blocks, b, training, mode in scaling_cases():
        if not rows or part != rows[-1]["part"]:
            print("\n" + ("Part 1: PPO-Q RL workloads" if part == 1 else "Part 2: PQCLayer scaling"))
            print(f"{'Workload':<34} {'Q':>2} {'Blk':>3} {'Batch':>5} {'Step':<7} {'Memory':<8} "
                  f"{'T2 ms':>9} {'T3 ms':>9} {'Speedup':>8} {'T2 MiB':>9} {'T3 MiB':>9}  T2/T3")
        warmup, iters = (1, 3) if n >= 20 else (3, 10)
        step = "train" if training else "no_grad"
        row = dict(part=part, case=label, n_wires=n, n_blocks=blocks, batch_size=b,
                   step=step, memory_mode=mode, warmup=warmup, iters=iters, speedup=None)
        for tier, fusion in (("t2", "0"), ("t3", "1")):
            ms = peak = None
            if unavailable:
                status = "SKIP"
                row["reason"] = unavailable
            elif tier == "t3" and missing:
                status = "FAIL"
                row["t3_error"] = "Missing fusion API: " + ", ".join(missing)
            else:
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    with patch.dict(os.environ, TQ_TRITON_FUSION=fusion, TQ_MEMORY_MODE=mode):
                        ms, peak = time_layer(n, blocks, b, training, device, warmup, iters)
                    status = "OK"
                except Exception as exc:
                    oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    status = "OOM" if oom else "FAIL"
                    row[f"{tier}_error"] = f"{type(exc).__name__}: {exc}"
            row.update({f"{tier}_ms": ms, f"{tier}_vram_mb": peak, f"{tier}_status": status})
        if row["t2_ms"] is not None and row["t3_ms"] is not None:
            row["speedup"] = row["t2_ms"] / row["t3_ms"]
        values = []
        for key in ("t2_ms", "t3_ms", "speedup", "t2_vram_mb", "t3_vram_mb"):
            value = row[key]
            values.append("-" if value is None else f"{value:.2f}" + ("x" if key == "speedup" else ""))
        print(f"{label:<34} {n:2} {blocks:3} {b:5} {step:<7} {mode:<8} "
              f"{values[0]:>9} {values[1]:>9} {values[2]:>8} {values[3]:>9} {values[4]:>9}  "
              f"{row['t2_status']}/{row['t3_status']}", flush=True)
        for key in ("t2_error", "t3_error"):
            if key in row:
                print(f"  {key}: {row[key]}")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("accuracy", "scaling", "all"), default="all")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--json", type=Path, help="Write detailed accuracy and timing rows to JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    device = torch.device(args.device)
    report = dict(mode=args.mode, device=str(device), backend="triton", tier2=1, tol=args.tol)
    passed = True
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND="triton", TQ_TRITON_TIER2="1",
                    TQ_TRITON_FUSION="1", TQ_MEMORY_MODE="none"):
        from torchquantum.functional.triton_kernels import is_triton_available

        report["triton_available"] = is_triton_available()
        unavailable = None
        if device.type != "cuda":
            unavailable = "CPU selected; fusion kernels require CUDA/PPU"
        elif not report["triton_available"]:
            unavailable = "Triton runtime unavailable"
        fusion = None
        if not unavailable:
            try:
                fusion = import_module(FUSION_MODULE)
            except ModuleNotFoundError as exc:
                if exc.name != FUSION_MODULE:
                    raise
        kernels = {name: getattr(fusion, name, None) for name in CZ_KERNELS}
        missing = [name for name, fn in kernels.items() if fn is None]
        if unavailable:
            print(f"{unavailable}. API accuracy uses PyTorch fallback; fusion timings are skipped.")
            report["fallback_reason"] = unavailable
        if args.mode in ("accuracy", "all"):
            report["accuracy"] = accuracy_suite(device, args.tol, kernels, unavailable, fusion)
            passed = all(r["status"] != "FAIL" for r in report["accuracy"])
        if args.mode in ("scaling", "all"):
            report["scaling"] = scaling_suite(device, unavailable, missing)
            passed &= all("FAIL" not in (r["t2_status"], r["t3_status"]) for r in report["scaling"])
    report["pass"] = passed
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
