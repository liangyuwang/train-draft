"""Prepared FlashInfer math keeps live inputs and the inference transaction."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import mock

from test_inference_low_precision import _LowPrecisionCase


_PREPARE = "tierweave.runtime.backends.graphs.prepare_cuda_graph"


class _Replay:
    """CPU numerical double; native capture remains a separately gated test."""

    def __init__(self, call, operands, *, borrowed_inputs):
        self.call = call
        self.specs = self._specs(operands)
        self.borrowed = {index: self._binding(operands[index]) for index in borrowed_inputs}
        result = call(*operands)
        self.nbytes = (sum(value.numel() * value.element_size() for index, value in enumerate(operands)
                           if index not in self.borrowed) + result.untyped_storage().nbytes())
        self.calls = 0
        self.failure = None
        self.closed = False

    @staticmethod
    def _binding(value):
        return value.untyped_storage()._cdata, value.storage_offset()

    @staticmethod
    def _specs(operands):
        return tuple((tuple(value.shape), value.stride(), value.dtype, value.device, value.requires_grad)
                     for value in operands)

    def matches(self, operands):
        if self.closed:
            raise RuntimeError("closed graph")
        return (self._specs(operands) == self.specs
                and all(self._binding(operands[index]) == binding for index, binding in self.borrowed.items()))

    def __call__(self, *operands):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return self.call(*operands).detach().clone()

    def close(self):
        self.closed = True


class InferenceComputeGraphTests(_LowPrecisionCase):
    def setUp(self):
        super().setUp()
        self.graphs = []

    def model(self, *, tied=False):
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        model = build_gpt(GPTConfig(vocab_size=31, hidden_size=128, intermediate_size=128,
                                   num_heads=4, max_seq_len=16, num_layers=1),
                          GPTComponents(mlp="flashinfer_fp8_gelu", head="flashinfer_fp8"))
        if tied:
            model.blocks[0].mlp.down.weight = model.blocks[0].mlp.up.weight
        return model.to(dtype=self.torch.bfloat16).eval()

    def prepare(self, call, operands, *, borrowed_inputs):
        self.assertFalse(self.torch.is_inference_mode_enabled())
        self.assertFalse(self.torch.is_grad_enabled())
        graph = _Replay(call, operands, borrowed_inputs=borrowed_inputs)
        self.graphs.append(graph)
        return graph

    def engine(self, model=None, *, rows=(1, 2), values=None):
        from tierweave.inference import InferenceEngine, gpt_adapter

        adapter = gpt_adapter(self.model() if model is None else model, compute_graph_rows=rows)
        with self.fp8_library(), mock.patch(_PREPARE, side_effect=self.prepare):
            engine = InferenceEngine(adapter, num_pages=16, page_size=2,
                                     max_batch_size=2, weight_values=values)
        self.addCleanup(engine.close)
        return engine

    def test_loaded_weights_prefill_decode_and_shape_fallback(self):
        torch = self.torch
        model = self.model()
        values = {name: value.detach().clone() for name, value in model.named_parameters()}
        reference = self.engine(deepcopy(model), rows=(), values=values)
        with torch.no_grad():
            for value in model.parameters():
                value.zero_()
        engine = self.engine(model, values=values)
        self.assertEqual(len(self.graphs), 6)
        self.assertTrue(engine.adapter._compute._graphs_prepared)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        for selected in (engine, reference):
            selected.create("story")
        saved = None
        with mock.patch(_PREPARE, side_effect=AssertionError("online capture")):
            for phase, tokens in (("prefill", [[1, 2]]), ("decode", [[3]]), ("prefill", [[4, 5, 6]])):
                data = torch.tensor(tokens)
                expected = getattr(reference, phase)(("story",), data)
                actual = getattr(engine, phase)(("story",), data)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if saved is None:
                    saved = actual.clone()
                    first = actual
        torch.testing.assert_close(first, saved, rtol=0, atol=0)
        self.assertEqual(sum(graph.calls for graph in self.graphs), 6)
        self.assertEqual(engine.cached_length("story"), 6)
        self.assertEqual(engine.adapter.memory_requirements(num_pages=16, page_size=2)["compute_graphs.payload"],
                         sum(graph.nbytes for graph in self.graphs))
        self.assertEqual(engine.adapter._compute.nbytes,
                         sum(backend.nbytes for backend in engine.adapter._compute._backends.values())
                         + sum(graph.nbytes for graph in self.graphs))

    def test_tied_weights_share_graph_and_preparation_is_idempotent(self):
        engine = self.engine(self.model(tied=True), rows=(1,))
        self.assertEqual(len(self.graphs), 2)
        lease = engine.weights.acquire_weights(engine.adapter.parameter_keys, 0)
        try:
            with mock.patch(_PREPARE, side_effect=AssertionError("repeated preparation")):
                engine.adapter._compute.prepare_weights(lease)
        finally:
            engine.weights.release_weights(lease)
        self.assertEqual(len(self.graphs), 2)
        with self.assertRaisesRegex(RuntimeError, "live weight lease"):
            engine.adapter._compute.prepare_weights(lease)
        with self.assertRaisesRegex(RuntimeError, "version changed"):
            engine.adapter._compute.prepare_weights(SimpleNamespace(released=False, version=1))

    def test_native_failure_rolls_back_without_eager_retry_and_closes_graphs_first(self):
        torch = self.torch
        engine = self.engine(rows=(1,))
        engine.create("story")
        engine.prefill(("story",), torch.tensor([[1]]))
        compute = engine.adapter._compute
        self.graphs[0].failure = RuntimeError("native replay failed")
        backend = next(iter(compute._backends.values()))
        with mock.patch.object(backend, "calculate", side_effect=AssertionError("eager retry")):
            with self.assertRaisesRegex(RuntimeError, "native replay failed"):
                engine.decode(("story",), torch.tensor([[2]]))
        self.assertEqual(engine.cache.length("story"), 1)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        for backend in compute._backends.values():
            close = backend.close

            def checked_close(close=close):
                self.assertTrue(all(graph.closed for graph in self.graphs))
                close()

            backend.close = checked_close
        engine.close()
        self.assertTrue(all(graph.closed for graph in self.graphs))

    def test_source_mutation_rejects_before_replay(self):
        torch = self.torch
        engine = self.engine(rows=(1,))
        engine.create("story")
        engine.prefill(("story",), torch.tensor([[1]]))
        calls = sum(graph.calls for graph in self.graphs)
        key = next(iter(engine.adapter._compute._backends))[0][0]
        entry = engine.weights.entries[key]
        engine.weights.restore_many({key: (entry.backing + 0.1, 0)})
        with self.assertRaisesRegex(RuntimeError, "weight changed"):
            engine.decode(("story",), torch.tensor([[2]]))
        self.assertEqual(sum(graph.calls for graph in self.graphs), calls)
        self.assertEqual(engine.cache.length("story"), 1)

    def test_moe_graph_keeps_current_routing_and_prepares_weights_once(self):
        from functools import partial
        from test_flashinfer_moe_backend import MoEBackendTests
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
        from tierweave.modeling.gpt.components.ffn.moe import flashinfer_fp8_moe

        torch = self.torch
        native = MoEBackendTests("runTest")
        native.torch = torch
        native.setUp()
        model = build_gpt(GPTConfig(vocab_size=31, hidden_size=native.hidden,
            intermediate_size=native.intermediate, num_heads=4, max_seq_len=16, num_layers=1, bias=False),
            GPTComponents(mlp=partial(flashinfer_fp8_moe, num_experts=native.num_experts,
                                      top_k=native.top_k))).to(dtype=torch.bfloat16).eval()
        path = "tierweave.modeling.backends.flashinfer_moe"
        engines = []
        with mock.patch(path + "._check_device"), mock.patch(path + "._load_moe_api", side_effect=native.api), \
                mock.patch(_PREPARE, side_effect=self.prepare):
            for rows in ((1, 2), ()):
                engine = InferenceEngine(gpt_adapter(deepcopy(model), compute_graph_rows=rows),
                                         num_pages=16, page_size=2, max_batch_size=2)
                self.addCleanup(engine.close)
                engine.create("story")
                engines.append(engine)
        self.assertEqual(len(self.graphs), 2)
        self.assertEqual(native.prepared_count, 1)
        with mock.patch(_PREPARE, side_effect=AssertionError("online capture")):
            for phase, tokens in (("prefill", [[1, 2]]), ("decode", [[3]]), ("decode", [[4]])):
                actual, expected = (getattr(engine, phase)(("story",), torch.tensor(tokens)) for engine in engines)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(sum(graph.calls for graph in self.graphs), 3)
        self.assertEqual(native.prepared_count, 2)
        self.assertEqual(engines[0].adapter.memory_requirements(num_pages=16, page_size=2)["compute_graphs.payload"],
                         sum(graph.nbytes for graph in self.graphs))

    def test_partial_preparation_failure_retires_already_prepared_graphs(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        def prepare(call, operands, **options):
            if self.graphs:
                raise RuntimeError("native capture failed")
            return self.prepare(call, operands, **options)

        adapter = gpt_adapter(self.model(), compute_graph_rows=(1, 2))
        with self.fp8_library(), mock.patch(_PREPARE, side_effect=prepare):
            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                InferenceEngine(adapter, num_pages=16, page_size=2, max_batch_size=2)
        self.assertEqual(len(self.graphs), 1)
        self.assertTrue(self.graphs[0].closed)
        self.assertTrue(adapter._closed)

    def test_setup_completion_precedes_lease_release_even_when_preparation_raises(self):
        from dataclasses import replace
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.runtime.backends.device import prepare_device_operations

        for fail in (False, True):
            with self.subTest(preparation_raises=fail):
                self.graphs = []
                adapter = gpt_adapter(self.model(), compute_graph_rows=(1,))
                prepare = adapter.prepare_weights
                observed = []

                def prepare_then_fail(lease):
                    prepare(lease)
                    if fail:
                        raise RuntimeError("preparation failed after submission")

                def complete(event=None, *, resources):
                    engine, probe = resources
                    self.assertIsNone(event)
                    self.assertIs(engine.adapter, adapter)
                    self.assertFalse(probe.released)
                    self.assertFalse(adapter._closed)
                    self.assertTrue(all(entry.active_leases == 1 for entry in engine.weights.entries.values()))
                    self.assertTrue(all(not graph.closed for graph in self.graphs))
                    observed.append(resources)

                operations = replace(prepare_device_operations("cpu"), complete_external_event=complete)
                with self.fp8_library(), mock.patch(_PREPARE, side_effect=self.prepare), \
                        mock.patch.object(adapter, "prepare_weights", side_effect=prepare_then_fail), \
                        mock.patch("tierweave.inference.engine.execution.prepare_device_operations", return_value=operations):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "preparation failed after submission"):
                            InferenceEngine(adapter, num_pages=16, page_size=2, max_batch_size=2)
                    else:
                        engine = InferenceEngine(adapter, num_pages=16, page_size=2, max_batch_size=2)
                        self.addCleanup(engine.close)
                self.assertEqual(len(observed), 1)
                engine, probe = observed[0]
                self.assertTrue(probe.released)
                self.assertIsNone(engine._drain_error)
                if fail:
                    self.assertTrue(adapter._closed)
                    self.assertFalse(engine.weights.entries)
                    self.assertTrue(all(graph.closed for graph in self.graphs))
                else:
                    self.assertFalse(adapter._closed)
                    self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
                    engine.close()

    def test_failed_setup_completion_retains_engine_probe_and_native_resources(self):
        from dataclasses import replace
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.runtime.backends.device import prepare_device_operations

        retained = []
        failure = RuntimeError("setup completion unconfirmed")

        def complete(event=None, *, resources):
            self.assertIsNone(event)
            retained.append(resources)
            raise failure

        operations = replace(prepare_device_operations("cpu"), complete_external_event=complete)
        adapter = gpt_adapter(self.model(), compute_graph_rows=(1,))
        try:
            with self.fp8_library(), mock.patch(_PREPARE, side_effect=self.prepare), \
                    mock.patch("tierweave.inference.engine.execution.prepare_device_operations", return_value=operations):
                with self.assertRaisesRegex(RuntimeError, "setup completion unconfirmed") as raised:
                    InferenceEngine(adapter, num_pages=16, page_size=2, max_batch_size=2)
            self.assertIs(raised.exception, failure)
            self.assertEqual(len(retained), 1)
            engine, probe = retained[0]
            self.assertIs(engine._drain_error, failure)
            self.assertFalse(probe.released)
            self.assertFalse(adapter._closed)
            self.assertTrue(engine.weights.entries)
            self.assertTrue(all(entry.active_leases == 1 for entry in engine.weights.entries.values()))
            self.assertTrue(all(not graph.closed for graph in self.graphs))
            with self.assertRaisesRegex(RuntimeError, "remain retained"):
                engine.close()
            self.assertFalse(probe.released)
            self.assertFalse(adapter._closed)
        finally:
            if retained:
                engine, probe = retained[0]
                # This double executes CPU math synchronously. Confirm the real
                # task backend is drained before retiring the retained fixture;
                # production has no force-free or reset-drain operation.
                engine.backend.close()
                engine.weights.release_weights(probe)
                engine._drain_error = None
                adapter.close()
                engine.weights.entries.clear()
                engine._closed = True

    def test_private_capture_drain_failure_keeps_borrowed_weight_reader(self):
        from dataclasses import replace
        from tierweave.inference import InferenceEngine, gpt_adapter, load_weights
        from tierweave.runtime.backends.device import (
            IncompleteNativeCompletion, _quarantined_preparations, prepare_device_operations)

        adapter = gpt_adapter(self.model(), compute_graph_rows=(1, 2))
        weights = load_weights(adapter, {name: value.detach().clone()
                                       for name, value in adapter.parameters.items()})
        failure = IncompleteNativeCompletion("private preparation stream completion unconfirmed")
        observed = []
        retained_before = len(_quarantined_preparations)

        def prepare(call, operands, **options):
            if self.graphs:
                raise failure
            return self.prepare(call, operands, **options)

        def complete(event=None, *, resources):
            # The caller stream is successfully drained, but that says nothing
            # about the private capture stream that still reads these weights.
            observed.append(resources)

        operations = replace(prepare_device_operations("cpu"), complete_external_event=complete)
        try:
            with self.fp8_library(), mock.patch(_PREPARE, side_effect=prepare), \
                    mock.patch("tierweave.inference.engine.execution.prepare_device_operations", return_value=operations):
                with self.assertRaises(IncompleteNativeCompletion) as raised:
                    InferenceEngine(adapter, num_pages=16, page_size=2, max_batch_size=2, weights=weights)
            self.assertIs(raised.exception, failure)
            self.assertEqual(len(observed), 1)
            engine, probe = observed[0]
            self.assertIs(engine._drain_error, failure)
            self.assertFalse(probe.released)
            self.assertFalse(adapter._closed)
            self.assertTrue(all(entry.active_leases == 1 for entry in weights.entries.values()))
            self.assertTrue(all(not graph.closed for graph in self.graphs))
            self.assertEqual(_quarantined_preparations[-1][2], (engine, probe))
            with self.assertRaisesRegex(RuntimeError, "drained runtime"):
                weights.require_drained()
            with self.assertRaisesRegex(RuntimeError, "conflicts with readers"):
                weights.prepare_resident_publication(next(iter(weights.entries)), 1,
                                                     SimpleNamespace(retain=lambda value: None))
            with self.assertRaisesRegex(RuntimeError, "remain retained"):
                engine.close()
        finally:
            # No asynchronous work exists in this CPU failure double.
            if observed:
                engine, probe = observed[0]
                engine.backend.close()
                weights.release_weights(probe)
                engine._drain_error = None
                adapter.close()
                engine._closed = True
            del _quarantined_preparations[retained_before:]

    def test_graph_binding_rejects_execution_before_loaded_weight_preparation(self):
        from tierweave.inference import gpt_adapter
        from tierweave.runtime.backends.device import prepare_device_operations

        adapter = gpt_adapter(self.model(), compute_graph_rows=(1,))
        with self.fp8_library():
            operations = prepare_device_operations("cpu")
            adapter.resolve_execution(operations, num_pages=8, page_size=2, max_batch_size=2)
            adapter.prepare(operations)
        self.addCleanup(adapter.close)
        backend = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "Prepare loaded computation weights"):
            adapter._compute._linear(backend, None, None)
        with self.assertRaisesRegex(RuntimeError, "Prepare loaded computation weights"):
            adapter._compute._moe(backend, None, None, None, ())
        backend.operands.assert_not_called()
        backend.calculate.assert_not_called()

    def test_invalid_options_and_compiled_model_reject_before_preparation(self):
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import build_gpt

        for rows in ("all", (0,), (True,), (1, 1)):
            with self.subTest(rows=rows), self.assertRaises((ValueError, TypeError)):
                gpt_adapter(self.model(), compute_graph_rows=rows)
        model = self.model()
        with self.assertRaisesRegex(ValueError, "selected FlashInfer"):
            gpt_adapter(build_gpt(model.config).to(dtype=self.torch.bfloat16).eval(), compute_graph_rows=(1,))
        model.blocks[0].mlp.compile(backend="eager")
        with self.assertRaisesRegex(ValueError, "uncompiled"):
            gpt_adapter(model, compute_graph_rows=(1,))
