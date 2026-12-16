"""Real component and backend lifetimes with CPU substitutes for native FlashInfer operations."""
from contextlib import contextmanager
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkNotApplicable, BenchmarkUnavailable, get_benchmark, list_benchmarks
from tierweave.modeling import gpt
from tierweave.modeling.backends import flashinfer_linear as linear, flashinfer_moe as moe
from tierweave.modeling.gpt.components import low_precision as owner


def _comparisons():
    return [item for item in list_benchmarks(gpt) if item.workload.endswith(".low_precision")]


def _cpu(item):
    return replace(item, declaration=replace(item.declaration, devices=("cpu",)))


@contextmanager
def _native_doubles(torch):
    """Use E4M3 math and opaque IDs for NVFP4 storage. No NVFP4 arithmetic claims."""
    values = []

    def encode(value, global_scale, **kwargs):
        rows, width = value.shape
        # Preserve the matrix behind a unique ID through packing, copying and layout changes.
        values.append(value.float() * global_scale)
        return (torch.full((rows, width // 2), len(values) - 1, dtype=torch.uint8),
                torch.ones(rows, width // 16, dtype=torch.float8_e4m3fn))

    def decode(data):
        return values[int(data[0, 0])]

    def fp4(x, w, *scales, alpha, out_dtype, **kwargs):
        return ((decode(x) @ decode(w).T) * alpha).to(out_dtype)

    def fp8(x, w, sx, sw, dtype, **kwargs):
        return ((x.float() * sx).bmm(w.float() * sw)).to(dtype)

    def projections(backend):
        return (fp8, None, None) if backend == "flashinfer_fp8" else (fp4, encode, None)

    def prepare(w1, w2, **kwargs):
        return dict(gemm1_weights=w1, gemm2_weights=w2, gemm1_weights_scale=None, gemm2_weights_scale=None,
                    output1_scale_scalar=None, output1_scale_gate_scalar=None, output2_scale_scalar=None,
                    gemm1_alpha=None)

    def routed(*, hidden_states, topk_ids, gemm1_weights, gemm2_weights, **kwargs):
        first, second = gemm1_weights, gemm2_weights
        if first.dtype == torch.float8_e4m3fn:
            def blocks(data, scales):
                return data.float() * scales.repeat_interleave(128, 1).repeat_interleave(128, 2)

            first = blocks(first, kwargs["gemm1_weights_scale"])
            second = blocks(second, kwargs["gemm2_weights_scale"])
        elif first.dtype == torch.uint8:
            first = torch.stack([torch.cat((decode(up) * kwargs["output1_scale_scalar"][i],
                                            decode(gate) * kwargs["output1_scale_gate_scalar"][i]))
                                 for i, (up, gate) in enumerate(w.chunk(2) for w in first)])
            second = torch.stack([decode(w) * kwargs["output2_scale_scalar"][i] for i, w in enumerate(second)])
        indices, gates = topk_ids
        up, gate = torch.einsum("th,eih->tei", hidden_states.float(), first.float()).chunk(2, -1)
        result = torch.einsum("tei,ehi->teh", torch.nn.functional.silu(gate) * up, second.float())
        selected = result.gather(1, indices.long()[..., None].expand(-1, -1, result.shape[-1]))
        return (selected * gates[..., None]).sum(1).to(hidden_states.dtype)

    def experts(backend):
        helpers = SimpleNamespace(prepare_weights=prepare, prepare_activations=lambda x, **kwargs: (x, None))
        kernel = routed if backend == "flashinfer_fp8_moe" else lambda **kwargs: [routed(**kwargs)]
        return helpers, None, kernel, None

    def identity(x, *args):
        return x

    with (patch.object(owner, "_check_device"), patch.object(owner, "_require_flashinfer"),
          patch.object(linear, "_check_device"), patch.object(moe, "_check_device"),
          patch.object(linear, "_load_kernels", projections),
          patch.object(linear, "_load_quantized_helpers", return_value=(identity, encode)),
          patch.object(moe, "_load_moe_api", experts),
          patch.object(moe, "_load_nvfp4_layout", return_value=(identity, identity, identity))):
        yield


class LowPrecisionDiscoveryTests(unittest.TestCase):
    def test_all_registered_variants_have_a_local_owner_and_a_logical_reference(self):
        items = _comparisons()
        self.assertEqual(len(items), 5)
        covered = set()
        for item in items:
            self.assertEqual(len(item.candidates), 4)
            self.assertEqual(item.reference, item.logical.reference)
            self.assertEqual(item.declaration.devices, ("cuda",))
            self.assertFalse(item.distributed)
            covered.update((item.logical.kind, name) for name in item.candidates)
        registered = {(info.kind, info.name) for info in gpt.list_components()
                      if info.name.startswith(("flashinfer_fp8", "flashinfer_nvfp4"))}
        self.assertEqual(registered, covered)

    def test_unsupported_modes_and_boundaries(self):
        attention = get_benchmark(gpt, "attention.causal.low_precision")
        self.assertFalse(attention.case().conditions["cache"])
        for settings in ({"mode": "training"}, {"mode": "decode", "sequence_length": 1},
                         {"dtype": "float32"}, {"batch_size": 0}):
            with self.assertRaises(ValueError):
                attention.case(**settings)
        experts = get_benchmark(gpt, "ffn.moe.swiglu.low_precision")
        for settings in ({"dtype": "float16"}, {"bias": True}, {"top_k": 5}):
            with self.assertRaises(ValueError):
                experts.case(**settings)


@unittest.skipUnless(find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionTrialTests(unittest.TestCase):
    def test_expert_encoding_checks_geometry_and_never_populates_the_execution_cache(self):
        import torch

        with _native_doubles(torch):
            backend = moe.FlashInferMoEBackend("flashinfer_fp8_moe", 128, 256, 2, 1, torch.bfloat16,
                                               "cpu", quantized=True)
            weights = [torch.full((128, 256), i + 1, dtype=torch.bfloat16) for i in range(2)]
            try:
                with self.assertRaisesRegex(ValueError, "one or two"):
                    backend.prepare_weight_group(weights[:1])
                with self.assertRaisesRegex(ValueError, "logical expert"):
                    backend.prepare_weight_group([value.T for value in weights])
                slots = backend.prepare_weight_group(weights)
                self.assertEqual(slots["scale"].shape, (2, 1, 2))
                self.assertEqual(backend.nbytes, 0)
            finally:
                backend.close()
            with self.assertRaisesRegex(RuntimeError, "open"):
                backend.prepare_weight_group(weights)

    def test_complete_modules_preserve_operands_and_bind_native_backends(self):
        import torch

        before = torch.random.get_rng_state()
        for item in _comparisons():
            options = {"batch_size": 1, "sequence_length": 3}
            if item.logical.kind == "head":
                options.update(dtype="float16", mode="decode", sequence_length=1, vocab_size=137)
            if "num_experts" in item.declaration.defaults:
                options.update(intermediate_size=256, num_experts=3, top_k=2)
            expected = item.reference_outputs(**options)["output"]
            wide = item.reference_outputs(reference_dtype="float64", **options)["output"]
            self.assertEqual(wide.dtype, torch.float64)
            torch.testing.assert_close(wide.float(), expected, rtol=3e-4, atol=3e-5)
            case = _cpu(item).case(**options)
            with _native_doubles(torch):
                for name in (item.reference, *item.candidates):
                    with self.subTest(case=case.name, name=name), case.prepare(name) as trial:
                        output = trial.run()
                        trial.validate_sample(output)
                        actual = trial.snapshot(output)["output"]
                        torch.testing.assert_close(actual, trial.run())
                        self.assertFalse(actual.requires_grad)
                        self.assertEqual(trial.metadata.get("prequantized", False), "_quantized" in name)
                        # Relative error only characterizes the CPU doubles and catches wrong operands/order.
                        relative = (actual.float() - expected).norm() / expected.norm()
                        self.assertLess(relative.item(), 0.15 if "fp8" in name else 0.03)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_admission_precedes_operand_allocation(self):
        item = get_benchmark(gpt, "head.linear.low_precision")
        name = "flashinfer_fp8_quantized"
        with patch.object(owner, "comparison_operands", side_effect=AssertionError):
            with self.assertRaises(BenchmarkNotApplicable), item.case().prepare(name):
                self.fail()
            with self.assertRaisesRegex(BenchmarkNotApplicable, "128"), _cpu(item).case(hidden_size=65).prepare(name):
                self.fail()
            with self.assertRaisesRegex(BenchmarkNotApplicable, "NVIDIA"), _cpu(item).case().prepare(name):
                self.fail()
            with (patch.object(owner, "_check_device"), patch.object(owner, "_require_flashinfer",
                                                                     side_effect=ImportError("missing")),
                  self.assertRaisesRegex(BenchmarkUnavailable, "missing"), _cpu(item).case().prepare(name)):
                self.fail()

    def test_preparation_failure_releases_all_opened_backends(self):
        import torch

        item = get_benchmark(gpt, "ffn.dense.swiglu.low_precision")
        with (_native_doubles(torch),
              patch.object(linear.FlashInferLinearBackend, "run", side_effect=ValueError("failed")),
              patch.object(linear.FlashInferLinearBackend, "close") as close,
              self.assertRaisesRegex(ValueError, "failed"), _cpu(item).case().prepare("flashinfer_fp8_swiglu")):
            self.fail()
        self.assertEqual(close.call_count, 3)
