"""Same-device bounded optimizer batches preserve independent matrix updates."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.training.optimizers import OptimizerConfig, get_optimizer
from tierweave.training.optimizers import adamw, eager, matrix_batch, muon
from tierweave.training.state.store import ParameterStore


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class OptimizerMatrixBatchTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.rng = torch.Generator().manual_seed(421)

    def requests(self, shape, config, count, *, mode="update", device="cpu"):
        torch = self.torch
        requests, targets = [], []
        for i in range(count):
            value = (torch.randn(shape, generator=self.rng) * (10 ** (i - 2))).to(device)
            state = {"momentum": torch.randn(shape, generator=self.rng).to(device)}
            if mode == "finish":
                value, _ = get_optimizer(config).prepare(value, state, config, 3)
                state = {}
            targets.append((torch.empty_like(value, dtype=torch.float32),
                            {key: torch.empty_like(tensor) for key, tensor in state.items()}))
            requests.append((value, state, config, 3))
        return tuple(requests), tuple(targets)

    def test_updates_and_offload_continuations_use_original_per_matrix_math(self):
        torch = self.torch
        for mode in ("update", "finish"):
            for dtype in ("float32", "bfloat16"):
                for shape in ((4, 7), (7, 4)):
                    with self.subTest(mode=mode, dtype=dtype, shape=shape):
                        config = OptimizerConfig(orthogonal_dtype=dtype, ns_steps=3)
                        requests, targets = self.requests(shape, config, 4, mode=mode)
                        previous = [(value.clone(), {k: v.clone() for k, v in state.items()})
                                    for value, state, _, _ in requests]
                        store = ParameterStore("cpu", optimizer_matrix_batch_bytes=1 << 20)
                        try:
                            expected = tuple(eager.eager_optimizer_math(requests, mode, .625, None, 0))
                            with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
                                actual = tuple(store._optimizer_math(("bucket", "updates"), requests, mode=mode,
                                               coefficient=.625, destinations=targets))
                                self.assertEqual([len(call.args[0]) for call in write.call_args_list],
                                                 [4] if dtype == "float32" else [])
                        finally:
                            store.close()
                        for index, ((direction, state), (want, want_states)) in enumerate(zip(actual, expected)):
                            if dtype == "float32":
                                self.assertIs(direction, targets[index][0])
                                self.assertIs(state, targets[index][1])
                            torch.testing.assert_close(direction, want, rtol=1e-5, atol=1e-5)
                            torch.testing.assert_close(state, want_states, rtol=0, atol=0)
                            torch.testing.assert_close(requests[index][0], previous[index][0], rtol=0, atol=0)
                            torch.testing.assert_close(requests[index][1], previous[index][1], rtol=0, atol=0)

    def test_budget_controls_and_replica_boundaries(self):
        config = OptimizerConfig(ns_steps=1)
        requests, targets = self.requests((3, 4), config, 7)
        requests = (*requests[:4], (*requests[4][:2], replace(config, ns_steps=2), 3), *requests[5:])
        store = ParameterStore("cpu", optimizer_matrix_batch_bytes=2 * 3 * 4 * 64)
        self.addCleanup(store.close)
        with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
            tuple(store._optimizer_math(("bucket", "w"), requests, destinations=targets))
            self.assertEqual([len(call.args[0]) for call in write.call_args_list], [2, 2, 2])
            write.reset_mock()
            store._replicated_optimizer_boundaries = frozenset({("bucket", "w")})
            tuple(store._optimizer_math(("bucket", "w"), requests, destinations=targets))
            write.assert_not_called()
            tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 3 * 4 * 64))
            write.assert_not_called()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            ParameterStore("cpu", optimizer_matrix_batch_bytes=-1)

    @staticmethod
    def admission(request, target, cap, coefficient):
        return matrix_batch._request_spec(request, target, cap, coefficient, "update", {})

    def test_mixed_devices_or_dtypes_are_never_packed_together(self):
        torch = self.torch
        requests, targets = self.requests((3, 2), OptimizerConfig(), 2)
        val, state, config, step = requests[0]
        target, state_target = targets[0]
        cap = 1 << 20
        self.assertIsNone(self.admission((val, {"momentum": state["momentum"].to("meta")}, config, step),
                                           targets[0], cap, 1.))
        self.assertEqual(matrix_batch.matrix_batch_chunks(
            tuple((value, {"momentum": state["momentum"].to("meta")}, config, step)
                  for value, state, config, step in requests), "update", 1., None, cap, cpu_state_inputs=True), ())
        self.assertIsNone(self.admission(requests[0], (target.to("meta"), state_target), cap, 1.))
        self.assertIsNone(self.admission(requests[0], targets[0], cap, torch.empty((), device="meta")))
        mixed = ((val.bfloat16(), state, config, step), requests[1])
        with patch.object(eager, "_write_batch", side_effect=AssertionError("mixed precision")):
            tuple(eager.eager_optimizer_math(mixed, "update", 1., targets, cap))

    def test_clipping_bfloat16_storage_uses_fp32_matrix_math_and_private_outputs(self):
        torch = self.torch
        requests, targets = self.requests((5, 3), OptimizerConfig(ns_steps=3), 3)
        requests = tuple((value.bfloat16(), state, config, step) for value, state, config, step in requests)
        coefficient = torch.tensor(.45)
        actual = tuple(eager.eager_optimizer_math(requests, "update", coefficient, targets, 1 << 20))
        expected = eager.eager_optimizer_math(requests, "update", coefficient, None, 0)
        for ((direction, state), (wanted, momentum), (target, _)) in zip(actual, expected, targets):
            self.assertIs(direction, target)
            torch.testing.assert_close(direction, wanted, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(state, momentum, rtol=0, atol=0)

        value, state, config, step = requests[0]
        shared = torch.ones_like(value, dtype=torch.float32)
        overlapping = ((shared, state, config, step), (shared, state, config, step))
        result = tuple(eager.eager_optimizer_math(overlapping, "update", coefficient,
                       ((shared, targets[0][1]), targets[1]), 1 << 20))
        self.assertIsNot(result[0][0], shared)
        torch.testing.assert_close(shared, torch.ones_like(shared))

    def test_modes_and_observable_controls_keep_single_matrix_calls(self):
        torch = self.torch
        requests, targets = self.requests((8, 2), OptimizerConfig(), 2)
        with patch.object(eager, "_write_batch", side_effect=AssertionError("precision changed")), \
                patch.object(torch, "get_float32_matmul_precision", return_value="medium"):
            tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
        class Observable(float):
            def __eq__(self, other):
                raise AssertionError("optimizer grouping called custom equality")
        value, state, config, step = requests[0]
        changed = (value, state, replace(config, lr=Observable(config.lr)), step)
        self.assertIsNone(self.admission(changed, targets[0], 1 << 20, 1.))
        with torch.autocast("cpu"):
            self.assertIsNone(self.admission(requests[0], targets[0], 1 << 20, 1.))

    def test_changed_registered_algorithm_uses_each_matrix_independently(self):
        from types import MethodType

        torch = self.torch
        config = OptimizerConfig(ns_steps=1)
        algorithm = get_optimizer(config)

        def update(self, value, state, config, step):
            return value - value.mean(), state

        def finish(self, value, config, step):
            return value - value.mean()

        def phase(self, name, value, state, config, step):
            return value - value.mean(), {}

        @contextmanager
        def change_code(function, replacement):
            old = function.__code__
            try:
                function.__code__ = replacement.__code__
                yield
            finally:
                function.__code__ = old

        for name, replacement, mode in (("update_direction", update, "update"),
                                        ("finish", finish, "finish"), ("execute_phase", phase, "update")):
            requests, targets = self.requests((4, 3), config, 2, mode=mode)
            function = getattr(type(algorithm), name)
            mutations = (patch.object(algorithm, name, MethodType(replacement, algorithm)),
                         patch.object(type(algorithm), name, replacement),
                         change_code(function, replacement))
            for where, mutation in zip(("instance", "class", "code"), mutations):
                with self.subTest(name=name, where=where), mutation, patch.object(
                        eager, "_write_batch", side_effect=AssertionError("stale batch declaration")):
                    expected = tuple(eager.eager_optimizer_math(requests, mode, 1., None, 0))
                    actual = tuple(eager.eager_optimizer_math(requests, mode, 1., targets, 1 << 20))
                    for before, after in zip(expected, actual):
                        torch.testing.assert_close(before, after, rtol=0, atol=0)

        def center(matrix, ns_steps):
            return matrix - matrix.mean()

        for mutation in (patch.object(muon, "muon_orthogonalize", center),
                         change_code(muon.muon_orthogonalize, center)):
            with mutation, patch.object(eager, "_write_batch", side_effect=AssertionError("changed Muon kernel")):
                expected = tuple(eager.eager_optimizer_math(requests, "update", 1., None, 0))
                actual = tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
        with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
            tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
            write.assert_called_once()

    def test_optimizer_copy_and_unrelated_metadata_keep_batching(self):
        config = OptimizerConfig(ns_steps=2)
        algorithm = get_optimizer(config)
        requests, targets = self.requests((3, 4), config, 2)
        with patch.object(algorithm, "inspection_label", "owner", create=True), \
                patch.object(type(algorithm), "inspection_tag", True, create=True):
            # Python's copy machinery may cache __slotnames__ on the class.
            self.assertIsNot(deepcopy(algorithm), algorithm)
            with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
                tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
                write.assert_called_once()

    def test_interleaved_shapes_and_original_adamw_share_ready_matrix_batches(self):
        torch = self.torch
        config = OptimizerConfig(ns_steps=3)
        a, ta = self.requests((4, 7), config, 2)
        b, tb = self.requests((7, 4), config, 2)
        adam = OptimizerConfig(kind="adamw")
        value = torch.randn(7, generator=self.rng)
        state = get_optimizer(adam).initial_state(value, adam)
        adam_request = (value, state, adam, 3)
        adam_target = (torch.empty_like(value), {name: torch.empty_like(val) for name, val in state.items()})
        requests = (a[0], b[0], adam_request, a[1], b[1])
        targets = (ta[0], tb[0], adam_target, ta[1], tb[1])
        expected = tuple(eager.eager_optimizer_math(requests, "update", 1., None, 0))
        with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
            actual = tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
            self.assertEqual([[tuple(r[0].shape) for r, _ in call.args[0]] for call in write.call_args_list],
                             [[(4, 7)] * 2, [(7, 4)] * 2])
        for got, wanted in zip(actual, expected):
            torch.testing.assert_close(got, wanted, rtol=1e-5, atol=1e-5)

        for owner, name in ((get_optimizer(adam), "update_direction"),
                            (adamw, "adamw_moments"), (adamw, "adamw_direction")):
            with self.subTest(name=name), patch.object(owner, name, wraps=getattr(owner, name)) as call, \
                    patch.object(eager, "_write_batch", side_effect=AssertionError("opaque AdamW crossed")):
                actual = tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
                call.assert_called_once()
            for got, wanted in zip(actual, expected):
                torch.testing.assert_close(got, wanted, rtol=0, atol=0)

    def test_alias_with_intervening_adamw_prevents_early_candidate_write(self):
        torch = self.torch
        muon = OptimizerConfig(ns_steps=3)
        operands, targets = self.requests((5, 3), muon, 2)
        adam = OptimizerConfig(kind="adamw")
        gradient = torch.randn((3, 5), generator=self.rng)
        state = get_optimizer(adam).initial_state(gradient, adam)
        # The later Muon direction would overwrite AdamW's live gradient.
        requests = (operands[0], (gradient, state, adam, 3), operands[1])
        outputs = (targets[0], (torch.empty_like(gradient), {k: torch.empty_like(t) for k, t in state.items()}),
                   (gradient.view(5, 3), targets[1][1]))
        expected = tuple(eager.eager_optimizer_math(requests, "update", 1., None, 0))
        with patch.object(eager, "_write_batch", side_effect=AssertionError("aliased operand crossed")):
            for (direction, changes), (target, state_out), wanted in zip(
                    eager.eager_optimizer_math(requests, "update", 1., outputs, 1 << 20), outputs, expected):
                torch.testing.assert_close((direction, changes), wanted, rtol=0, atol=0)
                target.copy_(direction)
                for name, val in changes.items():
                    state_out[name].copy_(val)

    def test_custom_optimizer_can_change_a_later_muon_input(self):
        from tierweave.training.optimizers import catalog
        from tierweave.training.optimizers.adamw import AdamWOptimizer

        torch = self.torch
        muon = OptimizerConfig(ns_steps=2)
        requests, targets = self.requests((4, 3), muon, 2)
        changed = torch.eye(4, 3)

        class Custom(AdamWOptimizer):
            kind = "test_observable_adam"

            def update_direction(self, gradient, state, config, step):
                requests[1][0].copy_(changed)
                return super().update_direction(gradient, state, config, step)

        with patch.dict(catalog._algorithms, {Custom.kind: Custom()}):
            config = OptimizerConfig(kind=Custom.kind)
            value = torch.ones(3)
            state = get_optimizer(config).initial_state(value, config)
            operands = (requests[0], (value, state, config, 3), requests[1])
            outputs = (targets[0], (torch.empty_like(value), {k: torch.empty_like(v) for k, v in state.items()}),
                       targets[1])
            with patch.object(eager, "_write_batch", side_effect=AssertionError("custom action crossed")):
                result = tuple(eager.eager_optimizer_math(operands, "update", 1., outputs, 1 << 20))
            reference = get_optimizer(muon).update_direction(changed, requests[1][1], muon, 3)
            torch.testing.assert_close(result[2], reference, rtol=0, atol=0)

    def test_cuda_matrix_batches_stay_on_the_exact_cuda_device(self):
        torch = self.torch
        if torch.cuda.device_count() < 2:
            self.skipTest("Requires two CUDA devices")
        config = OptimizerConfig(orthogonal_dtype="float32")
        a, targets_a = self.requests((32, 8), config, 2, device="cuda:0")
        b, targets_b = self.requests((32, 8), config, 2, device="cuda:1")
        for device, expected_chunks in (("cpu", ((0, 1),)), ("cuda:1", ())):
            sources = tuple((value, {"momentum": state["momentum"].to(device)}, config, step)
                            for value, state, config, step in a)
            self.assertEqual(matrix_batch.matrix_batch_chunks(
                sources, "update", 1., None, 1 << 20, cpu_state_inputs=True), expected_chunks)
        requests, targets = (*a, *b), (*targets_a, *targets_b)
        with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
            result = tuple(eager.eager_optimizer_math(requests, "update", 1., targets, 1 << 20))
        self.assertEqual([len(call.args[0]) for call in write.call_args_list], [2, 2])
        expected = eager.eager_optimizer_math(requests, "update", 1., None, 0)
        for (direction, state), (want, want_state) in zip(result, expected):
            torch.testing.assert_close(direction, want, rtol=3e-4, atol=3e-4)
            torch.testing.assert_close(state, want_state)
