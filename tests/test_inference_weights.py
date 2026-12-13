"""Compute-weight loading, ownership and model-independent state boundaries."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class _UnsafeCheckpoint:
    pass


class InferenceWeightImportTests(unittest.TestCase):
    def test_public_loader_import_keeps_tensor_and_training_dependencies_lazy(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'flash_attn') or fullname.startswith('tierweave.training'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference import load_weights
assert callable(load_weights)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceWeightTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        self.torch = torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(84)
            self.model = build_gpt(GPTConfig(vocab_size=19, max_seq_len=16,
                hidden_size=8, num_heads=2, num_layers=1)).eval()
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "weights.pt"

    def adapter(self, model=None, **options):
        from tierweave.inference.adapters.gpt import gpt_adapter
        return gpt_adapter(self.model if model is None else model, **options)

    def values(self):
        return {name: value.detach().clone() for name, value in self.model.named_parameters()}

    def load(self, source, adapter=None):
        from tierweave.inference.weights import load_weights
        store = load_weights(self.adapter() if adapter is None else adapter, source, device="cpu")
        self.addCleanup(store.entries.clear)
        return store

    def engine(self, adapter=None, **options):
        from tierweave.inference.engine.execution import InferenceEngine
        engine = InferenceEngine(self.adapter() if adapter is None else adapter,
            num_pages=16, page_size=2, max_batch_size=2, **options)
        self.addCleanup(engine.close)
        return engine

    def test_canonical_names_map_to_store_keys_and_values_are_independent(self):
        torch = self.torch
        source = self.values()
        saved = {name: value.clone() for name, value in source.items()}
        names = {name: "published/" + name for name in source}
        store = self.load(source, self.adapter(parameter_names=names))
        self.assertEqual(set(store.entries), set(names.values()))
        store.require_version(0)
        for name, value in source.items():
            entry = store.entries[names[name]]
            self.assertNotEqual(entry.backing.data_ptr(), value.data_ptr())
            with torch.no_grad():
                value.add_(10)
            torch.testing.assert_close(entry.backing, saved[name], rtol=0, atol=0)
            torch.testing.assert_close(entry.gpu_weight, saved[name], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.load({names[name]: value for name, value in source.items()}, self.adapter(parameter_names=names))

    def test_cpu_source_precision_converts_to_declared_compute_dtype(self):
        torch = self.torch
        for source_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for compute_dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(source=source_dtype, compute=compute_dtype):
                    source = {name: value.to(source_dtype) for name, value in self.values().items()}
                    store = self.load(source, self.adapter(dtype=compute_dtype))
                    for name, value in source.items():
                        entry = store.entries[name]
                        self.assertEqual(entry.spec.dtype, str(compute_dtype).removeprefix("torch."))
                        torch.testing.assert_close(entry.backing, value.to(compute_dtype), rtol=0, atol=0)

    def test_plain_tensor_file_loads_without_a_model_specific_envelope(self):
        source = self.values()
        self.torch.save(source, self.path)
        store = self.load(self.path)
        self.path.unlink()
        for name, value in source.items():
            self.torch.testing.assert_close(store.entries[name].backing, value, rtol=0, atol=0)
        self.torch.save({"model": source, "model_args": {}}, self.path)
        with self.assertRaises((ValueError, TypeError)):
            self.load(self.path)

    def test_reshard_cross_axis_reads_only_requested_rows_and_converts_dtype(self):
        from tierweave.core.parameter_sharding import ParameterShard
        from tierweave.inference import WeightSource, load_weights
        from tierweave.resharding import Layout, Shard, Slot, TensorLayout

        torch = self.torch
        matrix = torch.arange(42, dtype=torch.float64).reshape(7, 6)
        local_name, identity = "local_qkv", ("weight", "qkv")
        def partition(axis, ranges, slot):
            return Shard.from_parameter_shard(ParameterShard("qkv", (7, 6), axis, ranges), (slot,))

        left, right = Slot(0, "matrix"), Slot(1, "matrix")
        source_layout = Layout((TensorLayout(identity, (7, 6), "float64", (
            partition(1, ((0, 2),), left), partition(1, ((2, 6),), right))),))
        source = WeightSource.from_mapping(source_layout, {left: matrix[:, :2], right: matrix[:, 2:]})
        ranges = ((1, 3), (5, 7))
        target = Layout((TensorLayout(identity, (7, 6), "bfloat16", (
            partition(0, ranges, Slot(0, local_name)), partition(0, ((0, 1), (3, 5)), Slot(1, local_name)))),))
        adapter = SimpleNamespace(parameters={local_name: torch.empty(4, 6)},
            parameter_names={local_name: "storage"}, parameter_dtypes={local_name: torch.bfloat16},
            parameter_keys=("storage",), check=lambda: None)
        calls = []
        def read(slot, offset, extent):
            calls.append((slot, offset, extent))
            return source.read(slot, offset, extent)

        store = load_weights(adapter, SimpleNamespace(layout=source.layout, read=read), target_layout=target)
        expected = torch.cat((matrix[1:3], matrix[5:7])).to(torch.bfloat16)
        torch.testing.assert_close(store.entries["storage"].backing, expected, rtol=0, atol=0)
        self.assertCountEqual(calls, [(slot, (row, 0), (2, width))
            for slot, width in ((left, 2), (right, 4)) for row in (1, 5)])
        store.require_version(0)

    def test_tied_alias_shard_loads_one_canonical_tensor(self):
        from tierweave.core.communication import GroupSpec
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
        from tierweave.inference import ModelLimits, TorchModelAdapter, WeightSource, load_weights, weight_target

        torch = self.torch
        model = torch.nn.Module()
        model.first = torch.nn.Linear(4, 2, bias=False)
        model.second = torch.nn.Linear(4, 2, bias=False)
        model.second.weight = model.first.weight
        declaration = ParameterShardingContract(GroupSpec("tp", "tp", (0, 1)), 1,
            (ParameterShard("weight", (4, 4), 0, ((2, 4),)),))
        declare_parameter_sharding(model.second, declaration)
        adapter = TorchModelAdapter(model.eval(), limits=ModelLimits(4, 8),
            cache_specs=(KVCacheSpec("cache", 1, 2),), parameter_names={"first.weight": "resident"})
        target = weight_target(adapter)
        self.assertEqual(tuple(target.specs), ("first.weight",))
        self.assertEqual(target.specs["first.weight"].key, "resident")
        self.assertEqual(target.layout.tensors[0].global_shape, (4, 4))
        value = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        store = load_weights(adapter, WeightSource.from_full({"first.weight": value}))
        self.assertEqual(tuple(store.entries), ("resident",))
        torch.testing.assert_close(store.entries["resident"].backing, value[2:])

    def test_handoff_target_projects_global_rank_and_binds_physical_weight_specs(self):
        from tierweave.core.communication import GroupSpec
        from tierweave.core.parameter_sharding import ParameterShard
        from tierweave.inference import weight_target
        from tierweave.resharding import Layout, Shard, Slot, TensorLayout
        from tierweave.runtime.weights import WeightSpec

        torch = self.torch
        group = GroupSpec("target.tp", "tp", (3, 7))
        qkv = ParameterShard("qkv", (12, 4), 0, ((2, 4), (6, 8), (10, 12)))
        adapter = SimpleNamespace(
            parameters={"qkv": torch.empty(6, 4, device="meta"), "packed": torch.empty(2, device="meta")},
            parameter_names={"qkv": "store/qkv", "packed": "store/packed"},
            parameter_dtypes={"qkv": torch.bfloat16, "packed": torch.uint8},
            parameter_keys=("store/qkv", "store/packed"), parameter_sharding={"qkv": (None, qkv)},
            parallel=SimpleNamespace(group=group, rank=1), check=lambda: None)
        target = weight_target(adapter)
        self.assertEqual(str(target.device), "cpu")
        qkv_shard = Shard.from_parameter_shard(qkv, (Slot(7, "qkv"),))
        packed_shard = Shard.full((2,), (Slot(7, "packed"),))
        self.assertEqual(target.layout, Layout((
            TensorLayout(("weight", "qkv"), (12, 4), "bfloat16", (qkv_shard,)),
            TensorLayout(("weight", "packed"), (2,), "uint8", (packed_shard,)))))
        self.assertEqual(target.specs, {"qkv": WeightSpec("store/qkv", owner_rank=7, dtype="bfloat16"),
                                       "packed": WeightSpec("store/packed", owner_rank=7, dtype="uint8")})

        parts = []
        for tensor in target.layout.tensors:
            name = tensor.id[-1]
            local, = tensor.shards
            replicas = Shard(local.local_shape, local.pieces, (Slot(1, name), Slot(9, name)))
            parts.append(TensorLayout(("checkpoint", name), tensor.global_shape, tensor.dtype, (replicas,)))
        explicit = Layout(tuple(parts))
        bound = weight_target(adapter, target_layout=explicit, target_participant=1)
        for tensor in bound.layout.tensors:
            self.assertEqual(tensor.id[0], "checkpoint")
            self.assertEqual(tensor.shards[0].slots, (Slot(1, tensor.id[-1]),))
        with self.assertRaisesRegex(ValueError, "Missing target"):
            weight_target(adapter, target_layout=explicit)

    def test_target_tiling_respects_declared_global_partition(self):
        from tierweave.core.parameter_sharding import ParameterShard
        from tierweave.inference import WeightSource, load_weights
        from tierweave.resharding import Layout, Piece, Shard, Slot, TensorLayout

        torch = self.torch
        whole = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        name = "proj"
        declared = ParameterShard(name, (5, 4), 0, ((2, 4),))
        adapter = SimpleNamespace(parameters={name: torch.empty(2, 4)}, parameter_names={name: name},
            parameter_keys=(name,), parameter_dtypes={name: torch.float32}, check=lambda: None,
            parameter_sharding={name: (None, declared)})
        source = WeightSource.from_full({name: whole})
        def tiled(first_row):
            pieces = tuple(Piece((first_row, start), (0, start), (2, 2)) for start in (0, 2))
            shard = Shard((2, 4), pieces, (Slot(0, name),))
            return Layout((TensorLayout(("weight", name), (5, 4), "float32", (shard,)),))

        for target in (None, tiled(2)):
            # A load may reuse an existing layout or build each target record once.
            with (
                self.subTest(explicit=target is not None),
                patch.object(Layout, "__post_init__", autospec=True, side_effect=Layout.__post_init__) as layouts,
                patch.object(TensorLayout, "__post_init__", autospec=True,
                             side_effect=TensorLayout.__post_init__) as tensors,
            ):
                store = load_weights(adapter, source, target_layout=target)
                self.assertLessEqual(layouts.call_count, 1)
                self.assertLessEqual(tensors.call_count, 1)
                torch.testing.assert_close(store.entries[name].backing, whole[2:4])
        with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
            with self.assertRaisesRegex(ValueError, "declared partition"):
                load_weights(adapter, source, target_layout=tiled(0))

    def test_explicit_target_reads_full_weights_only_file_and_preserves_raw_scalar(self):
        from tierweave.inference import load_weights
        from tierweave.resharding import Layout, Piece, Shard, Slot, TensorLayout

        torch = self.torch
        matrix = torch.arange(12, dtype=torch.uint8).reshape(3, 4)
        scale = torch.tensor(3.25)
        torch.save({"matrix": matrix, "scale": scale}, self.path)
        target = Layout((
            TensorLayout(("weight", "matrix"), (3, 4), "uint8",
                         (Shard((2, 2), (Piece((1, 1), (0, 0), (2, 2)),), (Slot(4, "packed"),)),)),
            TensorLayout(("weight", "scale"), (), "float32", (Shard.full((), (Slot(4, "scale"),)),))))
        parameters = {"packed": torch.empty(2, 2, dtype=torch.uint8), "scale": torch.empty(())}
        adapter = SimpleNamespace(parameters=parameters, parameter_names={key: key for key in parameters},
            parameter_keys=tuple(parameters), parameter_dtypes={key: value.dtype for key, value in parameters.items()},
            check=lambda: None)
        store = load_weights(adapter, self.path, target_layout=target, target_participant=4)
        torch.testing.assert_close(store.entries["packed"].backing, matrix[1:, 1:3])
        torch.testing.assert_close(store.entries["scale"].backing, scale)
        with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
            with self.assertRaisesRegex(ValueError, "Missing target"):
                load_weights(adapter, self.path, target_layout=target, target_participant=2)
            with self.assertRaisesRegex(ValueError, "dtype"):
                load_weights(adapter, {"matrix": matrix.float(), "scale": scale},
                             target_layout=target, target_participant=4)

    def test_rectangle_reader_failure_drops_private_store(self):
        from tierweave.inference import WeightSource, load_weights
        from tierweave.runtime.weights import WeightStore

        source = WeightSource.from_full(self.values())
        for bad_result in ("short", "dtype", "exception"):
            with self.subTest(bad_result=bad_result):
                calls, stores = [], []
                def read(slot, offset, extent):
                    part = source.read(slot, offset, extent)
                    calls.append(slot)
                    if len(calls) == 2:
                        if bad_result == "short":
                            return part.flatten()[:1]
                        if bad_result == "dtype":
                            return part.to(self.torch.float64)
                        raise OSError("read failed")
                    return part

                def allocate(**kwargs):
                    stores.append(WeightStore(**kwargs))
                    return stores[-1]

                with patch("tierweave.inference.weights.WeightStore", side_effect=allocate):
                    with self.assertRaises((ValueError, OSError)):
                        load_weights(self.adapter(), WeightSource(source.layout, read))
                self.assertEqual(len(stores), 1)
                self.assertEqual(stores[0].entries, {})

    def test_pickle_objects_have_no_unrestricted_load_fallback(self):
        self.torch.save(_UnsafeCheckpoint(), self.path)
        with self.assertRaises(pickle.UnpicklingError):
            self.load(self.path)

    def test_missing_extra_empty_and_nonstring_names_fail_before_allocation(self):
        source = self.values()
        missing = dict(source)
        missing.pop(next(iter(missing)))
        extra = dict(source, unknown=self.torch.ones(1))
        nonstring = {**source, 7: self.torch.ones(1)}
        for values in (missing, extra, {}, nonstring, [source]):
            with self.subTest(kind=type(values), keys=tuple(values) if isinstance(values, dict) else None):
                with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
                    with self.assertRaises((ValueError, TypeError)):
                        self.load(values)

    def test_late_shape_error_is_validated_before_store_allocation(self):
        source = self.values()
        key = next(reversed(source))
        source[key] = source[key].reshape(-1)[:1]
        with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
            with self.assertRaises(ValueError):
                self.load(source)

    def test_nonfloating_sparse_meta_and_nontensor_sources_are_rejected(self):
        torch = self.torch
        source = self.values()
        key = next(iter(source))
        original = source[key]
        invalid = (original.long(), original.to_sparse(), original.to("meta"),
                   torch.quantize_per_tensor(original, .1, 0, torch.qint8),
                   original.to(torch.complex64), original.tolist())
        for value in invalid:
            with self.subTest(kind=type(value), dtype=getattr(value, "dtype", None)):
                with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
                    with self.assertRaises((ValueError, TypeError)):
                        self.load({**source, key: value})

    def test_full_state_dict_aliases_and_buffers_are_not_silently_discarded(self):
        self.model.head.projection.weight = self.model.embedding.token.weight
        self.model.register_buffer("constant", self.torch.tensor(3.0))
        adapter = self.adapter()
        canonical = self.values()
        self.load(canonical, adapter)
        for extra in ({"head.projection.weight": self.model.head.projection.weight.detach()},
                      {"constant": self.model.constant}):
            with self.subTest(extra=tuple(extra)):
                with self.assertRaises(ValueError):
                    self.load({**canonical, **extra}, adapter)

    def test_adapter_schema_and_compute_dtype_are_validated(self):
        torch = self.torch
        source = {"matrix": torch.ones(2, 3)}
        valid = dict(parameters=source, parameter_names={"matrix": "target"},
                     parameter_keys=("target",), parameter_dtypes={"matrix": torch.float32}, check=lambda: None)
        for changed in ({"parameter_names": {}}, {"parameter_names": {"matrix": ""}},
                        {"parameter_keys": ("different",)}, {"parameter_dtypes": {}},
                        {"parameter_dtypes": {"matrix": torch.float64}}):
            with self.subTest(changed=tuple(changed)):
                with patch("tierweave.inference.weights.WeightStore", side_effect=AssertionError("allocated")):
                    with self.assertRaises((ValueError, TypeError)):
                        self.load(source, SimpleNamespace(**{**valid, **changed}))

    def test_loaded_values_drive_cached_execution_without_mutating_template(self):
        torch = self.torch
        source = self.values()
        tokens = torch.tensor([[1, 2, 4, 3, 7]])
        with torch.no_grad():
            expected = self.model(tokens)
        template = deepcopy(self.model)
        with torch.no_grad():
            for value in template.parameters():
                value.zero_()
        originals = {name: value for name, value in template.named_parameters()}
        engine = self.engine(self.adapter(template), weight_values=source)
        engine.create("sequence")
        parts = [engine.prefill(("sequence",), tokens[:, :2]),
                 engine.prefill(("sequence",), tokens[:, 2:4]),
                 engine.decode(("sequence",), tokens[:, 4:])]
        torch.testing.assert_close(torch.cat(parts, dim=1), expected, rtol=1e-5, atol=1e-6)
        engine.close()
        for name, value in template.named_parameters():
            self.assertIs(value, originals[name])
            self.assertEqual(torch.count_nonzero(value).item(), 0)
            self.assertIsNone(value.grad)

    def test_tied_parameters_load_once_and_preserve_borrowed_store(self):
        torch = self.torch
        self.model.head.projection.weight = self.model.embedding.token.weight
        source = self.values()
        self.assertNotIn("head.projection.weight", source)
        original = self.model.embedding.token.weight
        store = self.load(source)
        engine = self.engine(weights=store)
        engine.create("sequence")
        tokens = torch.tensor([[2, 3, 1]])
        with torch.no_grad():
            expected = self.model(tokens)
        torch.testing.assert_close(engine.prefill(("sequence",), tokens), expected, rtol=1e-5, atol=1e-6)
        engine.close()
        self.assertEqual(len(store.entries), len(source))
        self.assertIs(self.model.head.projection.weight, original)
        self.assertIs(self.model.embedding.token.weight, original)
        store.require_version(0)

    def test_retained_store_slot_supports_ordinary_inference_between_reloads(self):
        from tierweave.runtime.memory import PinnedPool
        from tierweave.runtime.weights import Residency, WeightSpec, WeightStore

        values = self.values()
        key = "embedding.token.weight"
        store = WeightStore(device="cpu")
        for name, value in values.items():
            residency = Residency.STREAMED if name == key else Residency.RESIDENT
            store.register(WeightSpec(name, residency=residency, dtype="float32"), value)
        with self.assertRaisesRegex(ValueError, "resident weight storage"):
            self.engine(self.adapter(decode_graph_batch_sizes=(1,)), weights=store)

        store.configure_retained_weights((key,))
        count = values[key].numel()
        store.device_pool = PinnedPool(count * 4, pin=False, device="cpu")
        for pool in (store.pool, store.device_pool):
            pool.prepare("retained_weights", {"float32": count}, 1)
        store.slots_configured = True
        tokens = self.torch.tensor([[2, 4]])
        with self.torch.no_grad():
            expected = self.model(tokens)
        for step in range(2):
            staged = store.stage_retained_weights(0)
            store.load_retained_weights(staged, SimpleNamespace(retain=lambda *args: None))
            staged.release()
            try:
                if step == 0:
                    engine = self.engine(weights=store)
                    engine.create("a")
                logits = engine.decode(("a",), tokens[:, step:step + 1])
                self.torch.testing.assert_close(logits, expected[:, step:step + 1], rtol=1e-5, atol=1e-6)
            finally:
                store.release_retained_weights()
        self.assertEqual(store.device_pool.used_bytes, 0)

    def test_meta_parameter_template_uses_explicit_cpu_weight_values(self):
        torch = self.torch
        source = self.values()
        tokens = torch.tensor([[1, 4, 2]])
        with torch.no_grad():
            expected = self.model(tokens)
        template = deepcopy(self.model).to("meta")
        engine = self.engine(self.adapter(template), weight_values=source)
        engine.create("sequence")
        torch.testing.assert_close(engine.prefill(("sequence",), tokens), expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(all(value.device.type == "meta" for value in template.parameters()))

    def test_loaded_execution_never_reopens_file_or_rediscovers_parameters(self):
        torch = self.torch
        self.torch.save(self.values(), self.path)
        store = self.load(self.path)
        engine = self.engine(weights=store)
        engine.create("sequence")
        engine.prefill(("sequence",), torch.tensor([[1, 2]]))
        self.path.unlink()
        with patch.object(torch, "load", side_effect=AssertionError("checkpoint read")), \
                patch.object(self.model, "named_parameters", side_effect=AssertionError("parameter discovery")), \
                patch.object(self.model, "named_modules", side_effect=AssertionError("module discovery")):
            engine.decode(("sequence",), torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("sequence"), 3)

    def test_owned_values_release_with_engine_and_empty_values_do_not_fallback(self):
        engine = self.engine(weight_values=self.values())
        store = engine.weights
        self.assertTrue(store.entries)
        engine.close()
        self.assertEqual(store.entries, {})
        with self.assertRaises(ValueError):
            self.engine(weight_values={})

    def test_borrowed_store_and_weight_values_are_mutually_exclusive(self):
        store = self.load(self.values())
        before = dict(store.entries)
        with self.assertRaises(ValueError):
            self.engine(weights=store, weight_values=self.values())
        self.assertEqual(store.entries, before)
        store.require_version(0)

    def test_engine_construction_failure_releases_owned_loaded_weights(self):
        from tierweave.inference.weights import load_weights
        allocated = []

        def capture(*args, **kwargs):
            store = load_weights(*args, **kwargs)
            allocated.append(store)
            return store

        with patch("tierweave.inference.engine.execution.load_weights", side_effect=capture), \
                patch("tierweave.inference.engine.execution.PagedKVCache", side_effect=RuntimeError("cache setup failed")):
            with self.assertRaisesRegex(RuntimeError, "cache setup failed"):
                self.engine(weight_values=self.values())
        self.assertEqual(len(allocated), 1)
        self.assertEqual(allocated[0].entries, {})

    def test_partial_store_allocation_is_released_when_registration_fails(self):
        from tierweave.runtime.weights import WeightStore
        allocated = []

        class FailingStore(WeightStore):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                allocated.append(self)

            def register(self, spec, initial):
                if self.entries:
                    raise MemoryError("registration allocation failed")
                return super().register(spec, initial)

        with patch("tierweave.inference.weights.WeightStore", FailingStore):
            with self.assertRaisesRegex(MemoryError, "registration allocation failed"):
                self.load(self.values())
        self.assertEqual(len(allocated), 1)
        self.assertEqual(allocated[0].entries, {})


if __name__ == "__main__":
    unittest.main()
