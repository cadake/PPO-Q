"""Sweep static Triton launch configs (BLOCK/TILE_B, num_warps, num_stages) on PPU/GPU."""

import argparse
import gc
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))

try:
    import triton
except (ImportError, OSError):
    triton = None


LARGE_WORKLOADS = ((20, 16), (22, 16))
LARGE_BLOCKS = (128, 256, 512, 1024)
EXPVAL_BLOCKS = (256, 512, 1024, 2048)
LARGE_WARPS = (2, 4, 8)
STAGES = (1, 2, 3)

TAPE_WORKLOADS = (
    (4, 64, 1),   # 4q/64, 1-block PQCLayer (32 ops)
    (4, 64, 2),   # 4q/64, 2-block PQCLayer (52 ops)
    (4, 256, 1),  # 4q/256, 1-block PQCLayer (32 ops)
    (4, 256, 2),  # 4q/256, 2-block PQCLayer (52 ops)
)
TAPE_TILES = (4, 8, 16, 32)
TAPE_WARPS = (1, 2, 4, 8)


def make_state(n_wires: int, batch: int, device: torch.device) -> torch.Tensor:
    dim = 1 << n_wires
    scale = (2.0 * dim) ** -0.5
    raw = torch.randn((batch, dim, 2), device=device, dtype=torch.float32)
    raw.mul_(scale)
    return torch.view_as_complex(raw).reshape((batch,) + (2,) * n_wires).contiguous()


def build_pqc_tape_rows(n_wires: int, n_blocks: int):
    """Build exact PPO-Q PQCLayer tape rows: (opcode, b0, b1, slot, flags)."""
    from torchquantum.functional.triton_tier3_fusion import OP_CZ, OP_H, OP_RY, OP_RZ

    rows = []
    shared_slot = 0
    batch_slot = 0

    def bit(wire: int) -> int:
        return n_wires - 1 - wire

    for w in range(n_wires):
        rows.append((OP_H, bit(w), 0, -1, 0))

    for _ in range(n_blocks):
        for w in range(n_wires):
            rows.append((OP_RZ, bit(w), 0, shared_slot, 0))
            shared_slot += 1
        for w in range(n_wires):
            rows.append((OP_RY, bit(w), 0, shared_slot, 0))
            shared_slot += 1
        n_cz = n_wires if n_wires != 2 else n_wires - 1
        for w in range(n_cz):
            rows.append((OP_CZ, bit(w), bit((w + 1) % n_wires), -1, 0))
        for w in range(n_wires):
            rows.append((OP_RY, bit(w), 0, batch_slot, 2))
            batch_slot += 1
        for w in range(n_wires):
            rows.append((OP_RZ, bit(w), 0, batch_slot, 2))
            batch_slot += 1

    for w in range(n_wires):
        rows.append((OP_RZ, bit(w), 0, shared_slot, 0))
        shared_slot += 1
    for w in range(n_wires):
        rows.append((OP_RY, bit(w), 0, shared_slot, 0))
        shared_slot += 1

    return tuple(rows), shared_slot, batch_slot


def time_kernel(launch_fn, *, warmup: int, iters: int, device: torch.device, prep_fn=None) -> float:
    if prep_fn is not None:
        prep_fn()
    with torch.cuda.device(device):
        for _ in range(warmup):
            launch_fn()
        torch.cuda.synchronize(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for s, e in zip(starts, ends):
            s.record()
            launch_fn()
            e.record()
        torch.cuda.synchronize(device)
    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return float(statistics.median(times_ms))


def fmt_cfg(cfg: dict, block_key: str) -> str:
    st = cfg["num_stages"]
    st_s = "def" if st is None else str(st)
    return f"{block_key}={cfg[block_key]},W={cfg['num_warps']},S={st_s}"


def run_sweep(
    *,
    name: str,
    workload: str,
    block_key: str,
    blocks,
    warps_list,
    stages_list,
    default_cfg: tuple[int, int],
    make_launch,
    prep_fn,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict:
    def_block, def_warps = default_cfg
    base_cfg = {block_key: def_block, "num_warps": def_warps, "num_stages": None}
    base_ms = None
    base_err = None
    try:
        base_ms = time_kernel(
            make_launch(def_block, def_warps, None),
            warmup=warmup,
            iters=iters,
            device=device,
            prep_fn=prep_fn,
        )
    except Exception as exc:
        base_err = f"{type(exc).__name__}: {exc}"

    trials = []
    best_trial = None
    for blk, wrp, stg in itertools.product(blocks, warps_list, stages_list):
        cfg = {block_key: blk, "num_warps": wrp, "num_stages": stg}
        try:
            ms = time_kernel(
                make_launch(blk, wrp, stg),
                warmup=warmup,
                iters=iters,
                device=device,
                prep_fn=prep_fn,
            )
            entry = {**cfg, "ms": ms, "status": "OK"}
            if best_trial is None or ms < best_trial["ms"]:
                best_trial = entry
        except Exception as exc:
            entry = {**cfg, "ms": None, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        trials.append(entry)

    ok_count = sum(1 for t in trials if t["status"] == "OK")
    gain_pct = None
    if base_ms is not None and best_trial is not None and base_ms > 0:
        gain_pct = (base_ms - best_trial["ms"]) / base_ms * 100.0

    b_str = f"{base_ms:.4f}" if base_ms is not None else "FAIL"
    best_str = f"{best_trial['ms']:.4f}" if best_trial is not None else "FAIL"
    gain_str = f"{gain_pct:+.2f}%" if gain_pct is not None else "n/a"
    best_cfg_s = fmt_cfg(best_trial, block_key) if best_trial is not None else "none"
    print(
        f"[DONE] {name:<28} {workload:<16} "
        f"{b_str:>8} -> {best_str:>8} ms ({gain_str:>7})  "
        f"best=({best_cfg_s})  [{ok_count}/{len(trials)} ok]",
        flush=True,
    )

    return {
        "kernel": name,
        "workload": workload,
        "block_key": block_key,
        "baseline_cfg": base_cfg,
        "baseline_ms": base_ms,
        "baseline_error": base_err,
        "best_cfg": (
            {
                block_key: best_trial[block_key],
                "num_warps": best_trial["num_warps"],
                "num_stages": best_trial["num_stages"],
            }
            if best_trial is not None
            else None
        ),
        "best_ms": best_trial["ms"] if best_trial is not None else None,
        "gain_pct": gain_pct,
        "ok_configs": ok_count,
        "total_configs": len(trials),
        "trials": trials,
    }


def sweep_large_hbm(device: torch.device, warmup: int, iters: int) -> list[dict]:
    from torchquantum.functional.triton_kernels import _tq_1q_fwd_kernel
    from torchquantum.functional.triton_tier2_gates import (
        _tq_param_diag_fwd_kernel,
        _tq_rot_1q_bwd_kernel,
        _tq_rot_1q_fwd_kernel,
        _tq_ry_rz_bwd_kernel,
        _tq_ry_rz_fwd_kernel,
    )
    from torchquantum.functional.triton_tier3_fusion import _cz_metadata, _tq_cz_sequence_kernel
    from torchquantum.measurement.triton_measure import _tq_expval_all_z_fwd_kernel

    results = []
    for n_wires, batch in LARGE_WORKLOADS:
        workload = f"{n_wires}q/B{batch}"
        stride = 1 << n_wires
        pair_count = stride // 2
        n_elements = batch * stride
        bit_pos = n_wires // 2
        mib = n_elements * 8 / (1024 * 1024)
        print(f"\n=== Large-qubit HBM Sweep: {workload} ({mib:.0f} MiB/state) ===", flush=True)

        torch.manual_seed(42)
        state = make_state(n_wires, batch, device)
        out = torch.empty_like(state)
        grad_out = make_state(n_wires, batch, device)
        grad_state = torch.empty_like(state)

        state_r = torch.view_as_real(state.flatten(1))
        out_r = torch.view_as_real(out.flatten(1))
        grad_out_r = torch.view_as_real(grad_out.flatten(1))
        grad_state_r = torch.view_as_real(grad_state.flatten(1))

        mat = torch.linalg.qr(torch.randn((2, 2), dtype=torch.complex64)).Q.to(device).contiguous()
        mat_r = torch.view_as_real(mat)

        theta = torch.tensor([0.73], device=device, dtype=torch.float32)
        grad_theta = torch.zeros_like(theta)
        ry = torch.tensor([0.61], device=device, dtype=torch.float32)
        rz = torch.tensor([-0.47], device=device, dtype=torch.float32)
        grad_ry = torch.zeros_like(ry)
        grad_rz = torch.zeros_like(rz)

        ring_pairs = tuple((n_wires - 1 - w, n_wires - 1 - ((w + 1) % n_wires)) for w in range(n_wires))
        bit_a, bit_b = _cz_metadata(device, ring_pairs)
        seq_len = bit_a.numel()

        expval_out = torch.zeros((batch, n_wires), device=device, dtype=torch.float32)

        def _kw(blk, wrp, stg, extra=None):
            d = {"BLOCK": blk, "num_warps": wrp}
            if stg is not None:
                d["num_stages"] = stg
            if extra:
                d.update(extra)
            return d

        # 1. _tq_1q_fwd_kernel
        results.append(
            run_sweep(
                name="_tq_1q_fwd_kernel",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_1q_fwd_kernel[(triton.cdiv(pair_count, b), batch)](
                        state_r, mat_r, out_r, pair_count, stride, 0, bit_pos, **_kw(b, w, s)
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 2. _tq_rot_1q_fwd_kernel (AXIS=1 RY)
        results.append(
            run_sweep(
                name="_tq_rot_1q_fwd_kernel(RY)",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_rot_1q_fwd_kernel[(triton.cdiv(pair_count, b), batch)](
                        state_r, out_r, theta, pair_count, stride, 0, bit_pos, 1.0,
                        **_kw(b, w, s, {"AXIS": 1}),
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 3. _tq_rot_1q_bwd_kernel (AXIS=1 RY)
        results.append(
            run_sweep(
                name="_tq_rot_1q_bwd_kernel(RY)",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_rot_1q_bwd_kernel[(triton.cdiv(pair_count, b), batch)](
                        grad_out_r, grad_state_r, theta, state_r, grad_theta,
                        pair_count, stride, 0, bit_pos, 1.0,
                        **_kw(
                            b,
                            w,
                            s,
                            {
                                "AXIS": 1,
                                "NEED_STATE_GRAD": True,
                                "NEED_PARAM_GRAD": True,
                                "IS_BATCH_PARAM": False,
                            },
                        ),
                    )
                ),
                prep_fn=grad_theta.zero_,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 4. _tq_ry_rz_fwd_kernel
        results.append(
            run_sweep(
                name="_tq_ry_rz_fwd_kernel",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_ry_rz_fwd_kernel[(triton.cdiv(pair_count, b), batch)](
                        state_r, out_r, ry, rz, pair_count, stride, 0, 0, bit_pos,
                        **_kw(b, w, s, {"INVERSE": False}),
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 5. _tq_ry_rz_bwd_kernel
        results.append(
            run_sweep(
                name="_tq_ry_rz_bwd_kernel",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_ry_rz_bwd_kernel[(triton.cdiv(pair_count, b), batch)](
                        grad_out_r, grad_state_r, ry, rz, state_r, grad_ry, grad_rz,
                        pair_count, stride, 0, 0, bit_pos,
                        **_kw(
                            b,
                            w,
                            s,
                            {
                                "INVERSE": False,
                                "NEED_STATE_GRAD": True,
                                "NEED_RY": True,
                                "NEED_RZ": True,
                            },
                        ),
                    )
                ),
                prep_fn=lambda: (grad_ry.zero_(), grad_rz.zero_()),
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 6. _tq_param_diag_fwd_kernel (OP_KIND=0 RZ)
        results.append(
            run_sweep(
                name="_tq_param_diag_fwd_kernel(RZ)",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_param_diag_fwd_kernel[(triton.cdiv(stride, b), batch)](
                        state_r, out_r, theta, stride, stride, 0, bit_pos, 0, 1.0,
                        **_kw(b, w, s, {"OP_KIND": 0}),
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 7. _tq_cz_sequence_kernel (n_wires ring)
        results.append(
            run_sweep(
                name="_tq_cz_sequence_kernel(ring)",
                workload=workload,
                block_key="BLOCK",
                blocks=LARGE_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(256, 4),
                make_launch=lambda b, w, s: (
                    lambda: _tq_cz_sequence_kernel[(triton.cdiv(n_elements, b),)](
                        state_r, out_r, bit_a, bit_b, seq_len, n_elements, stride,
                        **_kw(b, w, s),
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # 8. _tq_expval_all_z_fwd_kernel
        results.append(
            run_sweep(
                name="_tq_expval_all_z_fwd_kernel",
                workload=workload,
                block_key="BLOCK",
                blocks=EXPVAL_BLOCKS,
                warps_list=LARGE_WARPS,
                stages_list=STAGES,
                default_cfg=(1024, 8),
                make_launch=lambda b, w, s: (
                    lambda: _tq_expval_all_z_fwd_kernel[(triton.cdiv(stride, b), batch)](
                        state_r, expval_out, stride, stride, n_wires, **_kw(b, w, s)
                    )
                ),
                prep_fn=expval_out.zero_,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        del state, out, grad_out, grad_state, state_r, out_r, grad_out_r, grad_state_r
        del mat, mat_r, theta, grad_theta, ry, rz, grad_ry, grad_rz, expval_out
        gc.collect()
        torch.cuda.empty_cache()

    return results


def sweep_small_tape(device: torch.device, warmup: int, iters: int) -> list[dict]:
    from torchquantum.functional.triton_tier3_fusion import (
        _tape_metadata,
        _tq_small_tape_bwd_kernel,
        _tq_small_tape_fwd_kernel,
    )

    results = []
    for n_wires, batch, n_blocks in TAPE_WORKLOADS:
        dim = 1 << n_wires
        rows, n_shared, n_batch = build_pqc_tape_rows(n_wires, n_blocks)
        n_ops = len(rows)
        workload = f"{n_wires}q/B{batch}/{n_blocks}blk({n_ops}op)"
        print(f"\n=== Small-qubit Gate-Tape Sweep: {workload} ===", flush=True)

        torch.manual_seed(42)
        state = make_state(n_wires, batch, device)
        out = torch.empty_like(state)
        grad_out = make_state(n_wires, batch, device)
        grad_state = torch.empty_like(state)

        state_r = torch.view_as_real(state)
        out_r = torch.view_as_real(out)
        grad_out_r = torch.view_as_real(grad_out)
        grad_state_r = torch.view_as_real(grad_state)

        shared = torch.randn((n_shared,), device=device, dtype=torch.float32)
        batch_p = torch.randn((n_batch, batch), device=device, dtype=torch.float32)
        grad_shared = torch.zeros_like(shared)
        grad_batch = torch.empty_like(batch_p)

        meta, _ = _tape_metadata(
            device, ("autotune_pqc", n_wires, n_blocks), rows, n_wires, n_shared, n_batch
        )

        # Current default in triton_tier3_fusion._tape_launch for dim=16: TILE_B=16, num_warps=4
        def_tile = min(16, 256 // dim)
        def_warps = 4 if def_tile * dim >= 128 else 2

        def _kw(tile_b, wrp, stg, extra=None):
            d = {"TILE_B": tile_b, "N_DIM": dim, "num_warps": wrp}
            if stg is not None:
                d["num_stages"] = stg
            if extra:
                d.update(extra)
            return d

        # 1. _tq_small_tape_fwd_kernel
        results.append(
            run_sweep(
                name="_tq_small_tape_fwd_kernel",
                workload=workload,
                block_key="TILE_B",
                blocks=TAPE_TILES,
                warps_list=TAPE_WARPS,
                stages_list=STAGES,
                default_cfg=(def_tile, def_warps),
                make_launch=lambda t, w, s: (
                    lambda: _tq_small_tape_fwd_kernel[(triton.cdiv(batch, t),)](
                        state_r, out_r, meta, shared, batch_p, batch, n_ops, **_kw(t, w, s)
                    )
                ),
                prep_fn=None,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        # Populate final_state for realistic backward sweep
        with torch.cuda.device(device):
            _tq_small_tape_fwd_kernel[(triton.cdiv(batch, def_tile),)](
                state_r, out_r, meta, shared, batch_p, batch, n_ops,
                TILE_B=def_tile, N_DIM=dim, num_warps=def_warps,
            )
            torch.cuda.synchronize(device)

        # 2. _tq_small_tape_bwd_kernel
        results.append(
            run_sweep(
                name="_tq_small_tape_bwd_kernel",
                workload=workload,
                block_key="TILE_B",
                blocks=TAPE_TILES,
                warps_list=TAPE_WARPS,
                stages_list=STAGES,
                default_cfg=(def_tile, def_warps),
                make_launch=lambda t, w, s: (
                    lambda: _tq_small_tape_bwd_kernel[(triton.cdiv(batch, t),)](
                        out_r, grad_out_r, grad_state_r, meta, shared, batch_p,
                        grad_shared, grad_batch, batch, n_ops,
                        **_kw(
                            t,
                            w,
                            s,
                            {
                                "NEED_STATE_GRAD": False,
                                "NEED_SHARED": True,
                                "NEED_BATCH": True,
                            },
                        ),
                    )
                ),
                prep_fn=grad_shared.zero_,
                warmup=warmup,
                iters=iters,
                device=device,
            )
        )

        del state, out, grad_out, grad_state, state_r, out_r, grad_out_r, grad_state_r
        del shared, batch_p, grad_shared, grad_batch
        gc.collect()
        torch.cuda.empty_cache()

    return results


def print_summary(rows: list[dict]) -> None:
    print("\n" + "=" * 116)
    print(
        f"{'Kernel':<30} {'Workload':<17} {'Default Cfg':<18} {'Best Cfg':<18} "
        f"{'Base ms':>9} {'Best ms':>9} {'Gain':>8}"
    )
    print("-" * 116)
    for r in rows:
        bk = r["block_key"]
        def_s = fmt_cfg(r["baseline_cfg"], bk)
        best_s = fmt_cfg(r["best_cfg"], bk) if r["best_cfg"] is not None else "FAIL"
        base_ms = f"{r['baseline_ms']:.4f}" if r["baseline_ms"] is not None else "FAIL"
        best_ms = f"{r['best_ms']:.4f}" if r["best_ms"] is not None else "FAIL"
        gain_s = f"{r['gain_pct']:+.2f}%" if r["gain_pct"] is not None else "n/a"
        print(
            f"{r['kernel']:<30} {r['workload']:<17} {def_s:<18} {best_s:<18} "
            f"{base_ms:>9} {best_ms:>9} {gain_s:>8}"
        )
    print("=" * 116)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON results")
    parser.add_argument("--iters", type=int, default=15, help="Timed iterations per config (default: 15)")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per config (default: 3)")
    args = parser.parse_args()

    if args.iters < 1 or args.warmup < 0:
        parser.error("--iters must be >= 1 and --warmup must be >= 0")
    if triton is None:
        print("ERROR: triton is not installed or failed to import.", file=sys.stderr)
        return 1
    if not torch.cuda.is_available():
        print("ERROR: CUDA/PPU device is not available.", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    dev_name = torch.cuda.get_device_name(device)
    t0 = time.perf_counter()
    print(
        f"Device: {dev_name} | PyTorch {torch.__version__} | Triton {getattr(triton, '__version__', 'unknown')} | "
        f"warmup={args.warmup}, iters={args.iters}",
        flush=True,
    )

    large_results = sweep_large_hbm(device, args.warmup, args.iters)
    tape_results = sweep_small_tape(device, args.warmup, args.iters)
    all_results = large_results + tape_results
    elapsed_s = time.perf_counter() - t0

    print_summary(all_results)
    print(f"Total sweep wall time: {elapsed_s:.1f}s")

    if args.json is not None:
        payload = {
            "device": dev_name,
            "torch_version": torch.__version__,
            "triton_version": getattr(triton, "__version__", "unknown"),
            "warmup": args.warmup,
            "iters": args.iters,
            "elapsed_s": elapsed_s,
            "results": all_results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
