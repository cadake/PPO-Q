"""Run with python test_layered_config.py from the PPO-Q checkout."""
import os
import sys
import unittest
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from model.models import PQCLayer
from torchquantum.backend_config import activate_config, resolve_fallback_complex_backend
from torchquantum.functional import fusion_opt, memory_opt, triton_tier2_gates as tier2
from torchquantum.functional.triton_kernels import is_triton_available

gw = import_module("torchquantum.functional.gate_wrapper")
measure = import_module("torchquantum.measurement.measurements")
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
LEVELS = [(0, False, None), (1, False, None), (2, False, None),
          (2, True, 2), (2, True, 4), (2, True, None)]
BUILTINS = set("rx ry crx cry rxx ryy rzx rz phaseshift u1 rzz crz cu1 hadamard paulix pauliy "
               "sx sxdg pauliz s sdg t tdg cz cs csdg ccz cnot swap toffoli cswap".split())


class LayeredConfigTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in list(os.environ):
            if key.startswith("TQ_"):
                del os.environ[key]
        tq.reset_triton_config()
        self.addCleanup(tq.reset_triton_config)

    def test_defaults_validation_and_live_env(self):
        self.assertEqual(tq.get_triton_config(), tq.TritonConfig(2, False, None, "none"))
        for key, values in {"triton_level": [3, -1, True, 1.0], "fusion": [1, "true"],
                            "max_fusion_gates": [-1, False, 1.5], "memory_mode": [1, "other"]}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises((ValueError, TypeError)):
                    tq.set_triton_config(**{key: value})
        with self.assertWarnsRegex(UserWarning, "requires triton_level=2"):
            self.assertFalse(tq.set_triton_config(triton_level=1, fusion=True).fusion)
        tq.reset_triton_config()
        for limit in (0, 1):
            self.assertFalse(tq.TritonConfig(fusion=True, max_fusion_gates=limit).effective_fusion)
        os.environ.update(TQ_TRITON_TIER2="off", TQ_MAX_FUSION_GATES="4", TQ_MEMORY_MODE=" Adjoint ")
        self.assertEqual(tq.get_triton_config(), tq.TritonConfig(1, False, 4, "adjoint"))
        os.environ.update(TQ_TRITON_TIER2="1", TQ_TRITON_FUSION="yes", TQ_MAX_FUSION_GATES="none")
        self.assertTrue(tq.get_triton_config().effective_fusion)
        for backend in ("native", "naive", "autograd_3gemm", "autograd_4gemm"):
            os.environ["TQ_COMPLEX_BACKEND"] = backend
            self.assertEqual(resolve_fallback_complex_backend(), backend)
            self.assertEqual(tq.get_triton_config(), tq.TritonConfig(0, False, None, "adjoint"))

    def test_precedence_and_restoration(self):
        os.environ["TQ_COMPLEX_BACKEND"] = "native"
        tq.set_triton_config(triton_level=2, max_fusion_gates=4)
        for cls in (tq.QuantumDevice, tq.NoiseDevice):
            dev = cls(2, triton_level=0)
            with tq.triton_config(triton_level=1, memory_mode="checkpoint"):
                self.assertEqual(dev.get_triton_config(), tq.TritonConfig(0, False, 4, "checkpoint"))
                dev.set_triton_config(max_fusion_gates=None)
                self.assertIsNone(dev.get_triton_config().max_fusion_gates)
                snap = tq.TritonConfig(fusion=True)
                with activate_config(snap):
                    self.assertIs(dev.get_triton_config(), snap)
                dev.reset_triton_config()
                self.assertEqual(dev.get_triton_config(), tq.TritonConfig(1, False, 4, "checkpoint"))
        with self.assertWarns(UserWarning):
            with tq.triton_config(triton_level=1, fusion=True):
                self.assertFalse(tq.get_triton_config().effective_fusion)
                self.assertTrue(tq.QuantumDevice(2, triton_level=2).get_triton_config().effective_fusion)
        self.assertEqual(tq.get_triton_config(), tq.TritonConfig(2, False, 4))
        tq.reset_triton_config()
        self.assertEqual(tq.get_triton_config().triton_level, 0)

    def test_module_context(self):
        class Circuit(tq.QuantumModule):
            def forward(self, dev):
                dev.hadamard(0)
                return tq.MeasureAll(tq.PauliZ)(dev)

        tq.set_triton_config(triton_level=2, max_fusion_gates=4)
        layer = PQCLayer(2, 1, triton_level=1, fusion=False, max_fusion_gates=None)
        circuit = Circuit(triton_level=1, fusion=False, max_fusion_gates=None)
        observed = []
        original = measure._should_use_triton_expval_all_z

        def probe(dev, wires, obs):
            observed.append(dev.get_triton_config())
            return original(dev, wires, obs)

        with patch.object(measure, "_should_use_triton_expval_all_z", probe):
            layer(torch.zeros(1, 2))
            circuit(tq.QuantumDevice(2))
            circuit(tq.QuantumDevice(2, triton_level=0))
        self.assertEqual(observed, [tq.TritonConfig(1), tq.TritonConfig(1), tq.TritonConfig(0)])
        for module in (layer, circuit):
            before = {key: val.clone() for key, val in module.state_dict().items()}
            module.reset_triton_config()
            module.set_triton_config(memory_mode="checkpoint")
            self.assertEqual(before.keys(), module.state_dict().keys())
            for key, value in module.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]))

    def test_registry_and_fallback(self):
        self.assertEqual(set(tq.list_triton_gates()), BUILTINS)
        aliases = {"h": "hadamard", "x": "paulix", "y": "pauliy", "z": "pauliz",
                   "xx": "rxx", "yy": "ryy", "zx": "rzx", "zz": "rzz", "cx": "cnot",
                   "p": "phaseshift", "cp": "cu1", "cr": "cu1", "cphase": "cu1",
                   "ccx": "toffoli", "ccnot": "toffoli"}
        self.assertEqual(tq.list_triton_gates(include_aliases=True), sorted(BUILTINS.union(aliases)))
        for alias, name in aliases.items():
            self.assertIs(tq.get_triton_gate_spec(alias.upper()), tq.get_triton_gate_spec(name))
        apply = Mock(side_effect=lambda state, *args: -state)
        spec = tq.register_triton_gate("test_gate", aliases=("test_alias",), arity=1,
                                       requires_params=False, supports_inverse=False, apply_state=apply)
        self.addCleanup(tq.unregister_triton_gate, spec.name)
        with patch.object(gw, "is_triton_available", return_value=True):
            for level, inverse, expected in [(2, False, -1), (1, False, 1), (2, True, 1)]:
                dev = tq.QuantumDevice(1, triton_level=level)
                tq.functional.gate_wrapper("test_alias", torch.eye(2), "bmm", dev, [0], inverse=inverse)
                self.assertEqual(dev.states[0, 0].item(), expected)
        self.assertEqual(apply.call_count, 1)
        tq.unregister_triton_gate("test_alias")
        self.assertIsNone(tq.get_triton_gate_spec(spec.name))

    def run_circuit(self, device, density, level, fusion, limit, mode):
        rng = torch.Generator().manual_seed(43)
        vec = torch.randn(2, 16, dtype=torch.complex64, generator=rng)
        vec /= vec.norm(dim=-1, keepdim=True)
        init = vec.unsqueeze(-1) * vec.conj().unsqueeze(-2) if density else vec
        state = init.to(device).reshape([2] + [2] * (8 if density else 4)).requires_grad_()
        params = torch.randn(2, 3, generator=rng).to(device).requires_grad_()
        angle = torch.tensor(0.31, device=device, requires_grad=True)
        dev = (tq.NoiseDevice if density else tq.QuantumDevice)(4, bsz=2, device=device)
        if density:
            dev.densities = state
        else:
            dev.states = state
        with tq.triton_config(triton_level=level, fusion=fusion, max_fusion_gates=limit, memory_mode=mode):
            dev.ry(0, params=angle)
            dev.rz(0, params=angle, inverse=True)
            dev.cz([1, 3])
            dev.rx(3, params=0.17)
            dev.u3(1, params=params)
            dev.crx([2, 0], params=angle)
            dev.rxx([2, 3], params=angle, inverse=True)
            dev.c3x([2, 1, 3, 0])
            dev.ry(2, params=angle)
        # Both the deferred read and the backward pass see a different ambient configuration.
        with tq.triton_config(triton_level=(level + 1) % 3, fusion=False, memory_mode="none"):
            out = dev.densities if density else dev.states
            weights = torch.randn(out.shape, dtype=torch.complex64, generator=rng).to(device)
            (out.conj() * weights).real.mean().backward()
        return [t.detach().cpu() for t in (out, state.grad, angle.grad, params.grad)]

    def test_cross_level_memory_and_unregistered_gates(self):
        for density in (False, True):
            with patch.dict(os.environ, TQ_COMPLEX_BACKEND="native"):
                reference = self.run_circuit("cpu", density, 0, False, None, "none")
            for device in DEVICES:
                for level, fusion, limit in LEVELS:
                    for mode in ("none", "checkpoint", "adjoint"):
                        with self.subTest(device=device, density=density, level=level, limit=limit, mode=mode):
                            result = self.run_circuit(device, density, level, fusion, limit, mode)
                            for actual, expected in zip(result, reference):
                                self.assertLess((actual - expected).abs().max().item(), 1e-5)

    def test_snapshot_during_flush_and_backward(self):
        original = gw.apply_unitary_bmm
        for mode in ("adjoint", "checkpoint"):
            observed = []

            def probe(state, matrix, wires):
                observed.append(tq.get_triton_config())
                return original(state, matrix, wires)

            dev = tq.QuantumDevice(2)
            with patch.object(gw, "apply_unitary_bmm", probe):
                with tq.triton_config(triton_level=1, memory_mode=mode) as first:
                    p = torch.tensor(0.4, requires_grad=True)
                    dev.rx(0, params=p)
                with tq.triton_config(triton_level=0, memory_mode=mode) as second:
                    dev.ry(1, params=p)
                out = dev.states
                self.assertEqual(observed, [first, second])
                observed.clear()
                out.real.sum().backward()
                self.assertEqual(set(observed), {first, second})
                self.assertEqual(observed[0], second)
                self.assertEqual(observed[-1], first)

    @unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
    def test_kernel_routing(self):
        for level in range(3):
            with self.subTest(level=level), ExitStack() as stack:
                def spy(module, fn):
                    return stack.enter_context(patch.object(module, fn, wraps=getattr(module, fn)))

                generic = [spy(gw, n) for n in ("triton_apply_unitary_1q", "triton_apply_unitary_2q", "triton_complex_bmm")]
                specialized = [spy(tier2, name) for name in
                               ("triton_apply_rot_1q", "triton_apply_fixed_1q", "triton_apply_rot_2q")]
                reversible = spy(import_module("torchquantum.functional.triton_3q_bmm"), "triton_apply_reversible_3q")
                measure_z = spy(measure, "triton_expval_all_z")
                fused = [spy(fusion_opt.tier3, "triton_apply_small_tape"), spy(tier2, "triton_apply_cx_sequence"),
                         spy(fusion_opt.tier3, "triton_apply_cz_sequence"), spy(tier2, "triton_apply_ry_rz_pair")]
                dev = tq.QuantumDevice(4, device="cuda", triton_level=level, fusion=False)
                dev.rx(0, params=0.4)
                dev.hadamard(1)
                dev.crx([2, 0], params=0.3)
                dev.toffoli([0, 2, 1])
                dev.c3x([0, 2, 1, 3])
                tq.MeasureAll(tq.PauliZ)(dev)
                self.assertEqual([m.called for m in generic], [level == 1, level == 1, level >= 1])
                self.assertEqual([m.called for m in specialized + [reversible, measure_z]], [level == 2] * 5)
                self.assertFalse(any(m.called for m in fused))

    def test_fusion_group_boundaries(self):
        # On CPU exercise the actual scheduler and substitute only eligibility and emission.
        # With Triton installed the same assertions observe real accelerator launches.
        hardware = is_triton_available()
        device = "cuda" if hardware else "cpu"
        for limit in (2, 4, None):
            chunks = [9] if limit is None else [limit] * (9 // limit) + [9 % limit]
            with self.subTest(limit=limit), ExitStack() as stack:
                tapes = []
                groups = {"cz": [], "cx": [], "rotation": []}
                small_flush = fusion_opt._SmallTapeBuffer.__call__
                emit = fusion_opt._LargeFusionBuffer._emit

                def observe_small(buf):
                    tapes.append(len(buf.ops))
                    if hardware:
                        small_flush(buf)

                def observe_large(buf, name, mat, wires, params=None, inverse=False):
                    if name in ("_fused_cz_sequence", "_fused_cx_sequence"):
                        groups[name[7:9]].append(len(wires))
                    else:
                        angles = params if isinstance(params, tuple) else (params,)
                        groups["rotation"].append(sum(float(p.item()) for p in angles))
                    if hardware:
                        emit(buf, name, mat, wires, params, inverse)

                stack.enter_context(patch.object(fusion_opt._SmallTapeBuffer, "__call__", observe_small))
                stack.enter_context(patch.object(fusion_opt._LargeFusionBuffer, "_emit", observe_large))
                if not hardware:
                    stack.enter_context(patch.object(torch.Tensor, "is_cuda", property(lambda _: True)))
                    stack.enter_context(patch.object(fusion_opt, "is_triton_available", return_value=True))
                    stack.enter_context(patch.object(tier2, "can_use_triton_tier2_state", return_value=True))
                    stack.enter_context(patch.object(fusion_opt.tier3, "can_use_triton_cz_sequence", return_value=True))
                small, large = (tq.QuantumDevice(n, device=device, fusion=True, max_fusion_gates=limit)
                                for n in (4, 10))
                for i in range(9):
                    small.rx(0, params=0.25)
                    if limit and (i + 1) % limit == 0:
                        self.assertIsNone(small._tq_fusion_buf)
                small.flush_pending()
                for gate in (large.cz, large.cnot):
                    for i in range(9):
                        gate([i % 9, 9])
                        if limit and (i + 1) % limit == 0:
                            self.assertIsNone(large._tq_fusion_buf)
                    large.flush_pending()
                large.ry(0, params=1.0)
                for _ in range(8):
                    large.rz(0, params=1.0)
                large.flush_pending()
                self.assertEqual(tapes, chunks)
                for lengths in groups.values():
                    self.assertEqual(lengths, chunks)
                # A full group on wire 0 must leave the unfinished group on wire 1 alone.
                groups["rotation"].clear()
                large.rz(1, params=1.0)
                for _ in range(limit or 4):
                    large.rz(0, params=1.0)
                large.ry(0, params=1.0)
                large.flush_pending()
                self.assertCountEqual(groups["rotation"], [limit or 4, 1, 1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
