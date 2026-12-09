"""Native function artifacts share executable choices, never a lazy compiler."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from tierweave.runtime.backends.compilation import (
    compile_artifact, load_compile_artifact, require_compile_artifact_support,
    run_compile_validation,
)


def _update(gradient, state, destination, coefficient):
    updated = state["momentum"] * 0.5 + gradient * coefficient
    destination.copy_(updated)
    return destination, updated


class _NativeConfig:
    compile_on_one_rank = False

    @contextmanager
    def patch(self, **options):
        previous = self.compile_on_one_rank
        self.compile_on_one_rank = options["compile_on_one_rank"]
        try:
            yield
        finally:
            self.compile_on_one_rank = previous


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CompileArtifactTests(unittest.TestCase):
    def test_missing_native_artifacts_fail_before_local_compilation(self):
        import torch

        with patch.object(torch.compiler, "load_compiled_function", None, create=True), \
                patch("torch.compile") as compile_call:
            with self.assertRaisesRegex(RuntimeError, "Shared compiled functions require"):
                require_compile_artifact_support()
            with self.assertRaisesRegex(RuntimeError, "Shared compiled functions require"):
                compile_artifact(_update, (), {"backend": "eager"})
            with self.assertRaisesRegex(RuntimeError, "Shared compiled functions require"):
                load_compile_artifact(b"artifact")
            compile_call.assert_not_called()

    def test_export_preserves_caller_choices_layout_aliases_and_lifetimes(self):
        import gc
        import weakref
        import torch
        from torch._subclasses.fake_tensor import FakeTensor

        config = _NativeConfig()
        storage = torch.arange(32, dtype=torch.float32)
        gradient, momentum, destination = storage[3:9:2], storage[10:16:2], storage[18:24:2]
        expected = storage.clone()
        references = [weakref.ref(value) for value in (storage, gradient, momentum, destination)]
        args = (gradient, {"momentum": momentum}, destination, torch.tensor(0.25))
        saved_paths, captures = [], []

        class Compiled:
            def save_compiled_function(self, path):
                saved_paths.append(path)
                Path(path).write_bytes(b"native-function-artifact")

        class Prepared:
            def aot_compile(self, inputs):
                examples, kwargs = inputs
                self_case.assertTrue(config.compile_on_one_rank)
                self_case.assertEqual(kwargs, {})
                g, state, target, coefficient = examples
                self_case.assertTrue(all(isinstance(t, FakeTensor) for t in (g, state["momentum"], target, coefficient)))
                self_case.assertEqual(g.stride(), (2,))
                self_case.assertEqual(g.storage_offset(), 3)
                self_case.assertEqual(target.storage_offset(), 18)
                self_case.assertEqual(g.untyped_storage()._cdata, state["momentum"].untyped_storage()._cdata)
                self_case.assertEqual(g.untyped_storage()._cdata, target.untyped_storage()._cdata)
                self_case.assertEqual(g.untyped_storage().device.type, "meta")
                # Even a backend that evaluates its examples only writes fake storage.
                _update(*examples)
                captures.append(tuple(weakref.ref(t) for t in (g, state["momentum"], target)))
                return Compiled()

        self_case = self
        supplied = {"backend": "inductor", "dynamic": True, "options": {"max_autotune": True}}
        with patch.object(torch.compiler, "config", config, create=True), \
                patch.object(torch.compiler, "load_compiled_function", lambda file: None, create=True), \
                patch("torch.compile", return_value=Prepared()) as compile_call:
            data = compile_artifact(_update, args, supplied)
        self.assertEqual(data, b"native-function-artifact")
        self.assertEqual(compile_call.call_count, 1)
        # Native AOT is a mechanism: callers select tuning/static-shape policy.
        # The native compiler itself is an explicit double in this layout test.
        self.assertEqual(compile_call.call_args.kwargs, {"backend": "inductor", "fullgraph": True,
            "dynamic": True, "options": {"max_autotune": True, "triton.cudagraphs": False,
                                         "freezing": False, "fallback_random": True}})
        self.assertEqual(supplied, {"backend": "inductor", "dynamic": True, "options": {"max_autotune": True}})
        self.assertFalse(config.compile_on_one_rank)
        self.assertFalse(Path(saved_paths[0]).exists())
        torch.testing.assert_close(storage, expected, rtol=0, atol=0)
        del args, storage, gradient, momentum, destination
        gc.collect()
        self.assertTrue(all(ref() is None for ref in references))
        self.assertTrue(all(ref() is None for capture in captures for ref in capture))

    def test_load_and_guard_failure_never_invoke_a_local_compiler(self):
        import torch

        calls = []

        def guarded(value):
            if value.shape != (3,):
                raise RuntimeError("GuardManager check failed")
            return value + 1

        def load(file):
            calls.append(file.read())
            return guarded

        with patch.object(torch.compiler, "config", _NativeConfig(), create=True), \
                patch.object(torch.compiler, "load_compiled_function", load, create=True), \
                patch("torch.compile", side_effect=AssertionError("follower compilation")):
            first = load_compile_artifact(b"same-native-artifact")
            second = load_compile_artifact(b"same-native-artifact")
            self.assertIs(first, guarded)
            torch.testing.assert_close(second(torch.zeros(3)), torch.ones(3))
            with self.assertRaisesRegex(RuntimeError, "GuardManager check failed"):
                first(torch.zeros(4))
            with self.assertRaises(TypeError):
                load_compile_artifact(b"")
        self.assertEqual(calls, [b"same-native-artifact"] * 2)

    def test_partial_native_capabilities_and_unsafe_inputs_fail_explicitly(self):
        import torch
        from types import SimpleNamespace
        from torch._functorch import config as functorch_config

        config = _NativeConfig()
        with patch.object(torch.compiler, "config", config, create=True), \
                patch.object(torch.compiler, "load_compiled_function", lambda file: None, create=True):
            with patch("torch.compile", return_value=lambda x: x):
                with self.assertRaisesRegex(RuntimeError, r"torch.compile\(.*aot_compile"):
                    compile_artifact(_update, (), {"backend": "eager"})
            with patch("torch.compile", return_value=SimpleNamespace(aot_compile=lambda args: object())):
                with self.assertRaisesRegex(RuntimeError, "save_compiled_function"):
                    compile_artifact(_update, (), {"backend": "eager"})
            with patch("torch.compile") as compile_call:
                with self.assertRaisesRegex(ValueError, "fullgraph=True"):
                    compile_artifact(_update, (), {"backend": "eager", "fullgraph": False})
                with self.assertRaisesRegex(TypeError, "scalar container leaves"):
                    compile_artifact(_update, (SimpleNamespace(tensor=torch.ones(2)),), {"backend": "eager"})
                compile_call.assert_not_called()
            with functorch_config.patch(fake_tensor_propagate_real_tensors=True), \
                    patch("torch.compile") as compile_call:
                with self.assertRaisesRegex(ValueError, "fake_tensor_propagate_real_tensors=False"):
                    compile_artifact(_update, (torch.ones(2),), {"backend": "eager"})
                compile_call.assert_not_called()
        self.assertFalse(config.compile_on_one_rank)

    def test_export_binds_sample_cuda_device_through_native_save(self):
        import torch
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        sample = FakeTensor(FakeTensorMode(), torch.empty(3, device="meta"), torch.device("cuda:1"))
        events = []

        @contextmanager
        def device_scope(device):
            self.assertEqual(device, torch.device("cuda:1"))
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        class Compiled:
            def save_compiled_function(self, path):
                events.append("save")
                Path(path).write_bytes(b"native-device-artifact")

        class Prepared:
            def aot_compile(self, inputs):
                self_case.assertEqual(events, ["enter"])
                self_case.assertEqual(inputs[0][0].device, torch.device("cuda:1"))
                events.append("compile")
                return Compiled()

        self_case = self
        with patch.object(torch.compiler, "config", _NativeConfig(), create=True), \
                patch.object(torch.compiler, "load_compiled_function", lambda file: None, create=True), \
                patch("torch.cuda.device", device_scope), patch("torch.compile", return_value=Prepared()):
            self.assertEqual(compile_artifact(lambda x: x + 1, (sample,), {"backend": "eager"}),
                             b"native-device-artifact")
        self.assertEqual(events, ["enter", "compile", "save", "exit"])

    def test_preparation_completes_cuda_scratch_before_exit_even_on_failure(self):
        import torch
        from types import SimpleNamespace

        for fail in (False, True):
            events = []

            @contextmanager
            def device_scope(device):
                self.assertEqual(device, torch.device("cuda:2"))
                events.append("enter")
                try:
                    yield
                finally:
                    events.append("exit")

            def load_and_validate(value, *, scale):
                events.append("call")
                if fail:
                    raise RuntimeError("validation failed after launch")
                return value * scale

            stream = SimpleNamespace(synchronize=lambda: events.append("complete"))
            with self.subTest(fail=fail), patch("torch.cuda.device", device_scope), \
                    patch("torch.cuda.current_stream", return_value=stream) as current:
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "after launch"):
                        run_compile_validation(load_and_validate, (3,), device="cuda:2", kwargs={"scale": 4})
                else:
                    self.assertEqual(run_compile_validation(load_and_validate, (3,), device="cuda:2",
                                                            kwargs={"scale": 4}), 12)
                current.assert_called_once_with(torch.device("cuda:2"))
            self.assertEqual(events, ["enter", "call", "complete", "exit"])
        with patch("torch.cuda.device", side_effect=AssertionError("CPU validation touched CUDA")):
            self.assertEqual(run_compile_validation(lambda: 7, device="cpu"), 7)

    def test_failed_preparation_drain_preserves_incomplete_native_contract(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tierweave.runtime.backends.device import IncompleteNativeCompletion

        for original in (None, ValueError("invalid calculation"),
                         IncompleteNativeCompletion("private capture completion unconfirmed")):
            with self.subTest(original=original):
                drain = RuntimeError("caller stream drain failed")
                stream = SimpleNamespace(synchronize=Mock(side_effect=drain))

                def prepare():
                    if original is not None:
                        raise original
                    return 7

                with patch("torch.cuda.device", return_value=nullcontext()), \
                        patch("torch.cuda.current_stream", return_value=stream):
                    with self.assertRaises(IncompleteNativeCompletion) as raised:
                        run_compile_validation(prepare, device="cuda:0")
                self.assertIs(raised.exception.__cause__, drain)
                self.assertIs(drain.__context__, original)
                stream.synchronize.assert_called_once()

    def test_native_artifact_roundtrip_uses_fresh_state_and_rejects_layout_change(self):
        import torch

        try:
            require_compile_artifact_support()
        except RuntimeError as error:
            self.skipTest(str(error))
        sample = torch.arange(32, dtype=torch.float32)
        expected = sample.clone()
        args = (sample[3:9:2], {"momentum": sample[10:16:2]}, sample[18:24:2], torch.tensor(0.25))
        with torch.no_grad():
            artifact = compile_artifact(_update, args, {"backend": "aot_eager"})
        torch.testing.assert_close(sample, expected, rtol=0, atol=0)
        first, second = load_compile_artifact(artifact), load_compile_artifact(artifact)
        with torch.no_grad(), patch("torch.compile", side_effect=AssertionError("local recompile")):
            for scale in (0.25, 0.75, 0.125):
                for loaded in (first, second):
                    current = torch.arange(32, dtype=torch.float32) * 2
                    gradient = current[3:9:2]
                    state, destination = {"momentum": current[10:16:2]}, current[18:24:2]
                    expected = state["momentum"] * 0.5 + gradient * scale
                    actual, _ = loaded(gradient, state, destination, torch.tensor(scale))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaises(RuntimeError):
                first(torch.ones(4), {"momentum": torch.ones(4)}, torch.empty(4), torch.tensor(0.5))


if __name__ == "__main__":
    unittest.main()
