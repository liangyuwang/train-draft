"""Optional numerical integration checks for the concrete block engine."""
import importlib.util
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import CommunicationCall
from tierweave.core import TaskGraph
from tierweave.training import CompiledStep, EngineConfig, TrainingEngine, suggested_parameter_order
from tierweave.training.adapters.contracts import Invocation
from tierweave.runtime import ExecutionResult
from tierweave.training import ParameterSpec
from tierweave.training.policy.step_behavior import StepBehavior
from tierweave.runtime import Residency


class EngineConfigurationTests(unittest.TestCase):
    def test_parameter_order_follows_final_backward_contribution(self):
        calls = [Invocation("first", SimpleNamespace(parameter_keys=("shared", "first"))),
                 Invocation("middle", SimpleNamespace(parameter_keys=("middle",))),
                 Invocation("last", SimpleNamespace(parameter_keys=("last", "shared")))]
        self.assertEqual(suggested_parameter_order(calls), ("last", "middle", "shared", "first"))

    def test_compiled_dependency_plan_handles_shared_uses_and_bounded_windows(self):
        from tierweave.training import Microbatch

        class TensorDescription:
            shape = (2, 2)

            def numel(self):
                return 4

            def element_size(self):
                return 4

        tensor_module = ModuleType("torch")
        tensor_module.Tensor = TensorDescription
        calls = [Invocation("first", SimpleNamespace(parameter_keys=("shared",))),
                 Invocation("middle", SimpleNamespace(parameter_keys=("middle",))),
                 Invocation("again", SimpleNamespace(parameter_keys=("shared",)))]
        entries = {
            key: SimpleNamespace(
                spec=ParameterSpec(key, residency=Residency.STREAMED if key == "shared" else Residency.RESIDENT,
                                   dtype="float32"),
                backing=TensorDescription(), gradient=TensorDescription(),
                optimizer_state={"momentum": TensorDescription()}, version=0,
            ) for key in ("shared", "middle")
        }
        store = SimpleNamespace(entries=entries, rank=0, device=SimpleNamespace(type="cpu"),
                                pool=SimpleNamespace(capacity_bytes=4096))
        # Only compile the dependency plan. No tensor kernel or fake GPU result
        # is executed; numeric behavior has separate optional-PyTorch tests.
        with patch.dict("sys.modules", {"torch": tensor_module}):
            for window in (1, 2):
                for clipping in (None, 1.0):
                    engine = TrainingEngine(store, calls, None,
                        config=EngineConfig(prefetch_depth=window, optimizer_window=window, max_grad_norm=clipping))
                    plan = engine.compile_step(
                        [Microbatch(TensorDescription()), Microbatch(TensorDescription())], lambda *_: None
                    )
                    plan.graph.validate()
                    self.assertEqual(plan.graph.tasks["step0/reduce/shared"].dependencies, ("step0/mb1/backward",))
                    self.assertEqual(plan.graph.tasks["step0/reduce/middle"].dependencies, ("step0/mb1/b1",))
                    self.assertIn("step0/accept_gradients", plan.graph.tasks["step0/optimizer/shared/apply"].dependencies)
                    if clipping is not None:
                        self.assertIn("step0/accept_gradients", plan.graph.tasks["step0/optimizer/shared/compute"].dependencies)
                        self.assertNotIn("step0/global_gradient_scale", plan.graph.tasks)

    def test_windows_and_costs_are_validated(self):
        for settings in ({"prefetch_depth": 1.5}, {"optimizer_window": True}, {"max_grad_norm": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                EngineConfig(**settings)
        for duration in (-1, float("inf"), True):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                Invocation("block", None, forward_seconds=duration)

    def test_manifest_is_preflighted_once_and_changes_fail_before_execution(self):
        from tierweave.training.optimizers.runtime import OptimizerRuntimeAdmission

        # Isolate distributed certification from tensor execution; no GPU or
        # torch import is needed to check this orchestration contract.
        engine = object.__new__(TrainingEngine)
        engine._running = False
        engine._failed = False
        engine._validated_manifest = None
        engine._control_group = None
        engine._mesh = None
        engine._record_external_event = None
        engine.optimizer_plan = None
        engine.layout_plan = None
        engine._optimizer_runtime = OptimizerRuntimeAdmission()
        engine.version = 0
        engine._phases = {"default": SimpleNamespace(behavior=StepBehavior())}
        engine.store = SimpleNamespace(device=SimpleNamespace(type="cpu"), entries={})
        engine.communicator = SimpleNamespace(groups=SimpleNamespace(preflight=Mock()))
        engine.executor = SimpleNamespace(backend=SimpleNamespace(), capacities={}, max_in_flight=64,
            run=Mock(return_value=ExecutionResult({"result": 1.0}, (), 0.0)))
        manifest = (CommunicationCall(0, "world", "reduce", (2, 2), "float32", root=0),)
        engine._cached_step = Mock(return_value=SimpleNamespace(
            template=CompiledStep(TaskGraph(), "result", manifest)))
        engine._graph_signature = lambda plan: plan.graph.execution_signature()
        engine.train_step([], None, control_group=object())
        engine.train_step([], None)
        self.assertEqual(engine.communicator.groups.preflight.call_count, 1)
        self.assertEqual(engine.executor.run.call_count, 2)
        changed = (CommunicationCall(0, "world", "reduce", (3, 2), "float32", root=0),)
        engine._cached_step.return_value = SimpleNamespace(template=CompiledStep(TaskGraph(), "result", changed))
        with self.assertRaises(RuntimeError):
            engine.train_step([], None)
        self.assertEqual(engine.executor.run.call_count, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependencies are downloaded")
class EngineNumericsTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training import Microbatch, TrainingEngine
        from tierweave.runtime import Executor
        from tierweave.training import OptimizerConfig
        from tierweave.training import ParameterSpec, ParameterStore
        from tierweave.runtime import Residency
        from tierweave.runtime import TorchBackend

        self.torch = torch
        self.FunctionalBlock = FunctionalBlock
        self.Microbatch = Microbatch
        self.TrainingEngine = TrainingEngine
        self.Executor = Executor
        self.OptimizerConfig = OptimizerConfig
        self.ParameterSpec = ParameterSpec
        self.ParameterStore = ParameterStore
        self.Residency = Residency
        self.TorchBackend = TorchBackend
        self.backends = []
        self.expected_backend_failures = {}
        torch.manual_seed(402)

    def tearDown(self):
        for backend in self.backends:
            try:
                backend.close()
            except BaseException as error:
                expected = self.expected_backend_failures.get(backend)
                if expected is None or not isinstance(error, expected):
                    raise

    def make_engine(self, module, *, streamed=True, repeats=1, clip=None, capacity=1 << 16,
                    gradients=None, device="cpu"):
        config = self.OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
        store = self.ParameterStore(device, max_pinned_bytes=capacity)
        names = {}
        for name, parameter in module.named_parameters():
            policy = self.Residency.STREAMED if streamed else self.Residency.RESIDENT
            # A mapping permits explicit mixed-residency coverage.
            if isinstance(streamed, dict):
                policy = streamed[name]
            where, dtype = (gradients or {}).get(name, ("device", "float32"))
            store.register(self.ParameterSpec(name, residency=policy, optimizer=config, dtype="float32",
                                              gradient_residency=where, grad_storage_dtype=dtype),
                           parameter.detach().clone())
            names[name] = name
        block = self.FunctionalBlock(module, names)
        backend = self.TorchBackend(device, cpu_workers=2)
        self.backends.append(backend)
        calls = [Invocation(f"call{index}", block, forward_seconds=0.01, backward_seconds=0.02)
                 for index in range(repeats)]
        return self.TrainingEngine(store, calls, self.Executor(backend),
                                   config=EngineConfig(max_grad_norm=clip)), config

    @staticmethod
    def loss(output, target):
        return (output - target).square().sum()

    def test_changing_adamw_implementation_invalidates_prepared_transfer_slots(self):
        from tierweave.training.optimizers import get_optimizer

        engine, config = self.make_engine(self.torch.nn.Linear(3, 3))
        algorithm = get_optimizer(config)
        with patch.object(algorithm, "apply_master_", wraps=algorithm.apply_master_):
            with self.assertRaisesRegex(ValueError, "rebuild storage and engine"):
                engine.slot_layouts()
        self.assertIn("optimizer_gradient", engine.slot_layouts()[0])

    def test_two_steps_resident_streamed_and_mixed_match(self):
        import copy

        torch = self.torch
        model = torch.nn.Linear(3, 3)
        policies = [False, True, {"weight": self.Residency.STREAMED, "bias": self.Residency.RESIDENT}]
        engines = [self.make_engine(copy.deepcopy(model), streamed=policy)[0] for policy in policies]
        for version in (1, 2):
            batches = [self.Microbatch(torch.randn(2, 3), torch.randn(2, 3)) for _ in range(3)]
            results = [engine.train_step(batches, self.loss, loss_scale=1 / 18) for engine in engines]
            for result in results:
                self.assertEqual(result.version, version)
                self.assertAlmostEqual(result.local_loss, results[0].local_loss, places=6)
            for engine in engines:
                self.assertEqual(engine.store.pool.used_bytes, 0)
                for key, entry in engine.store.entries.items():
                    self.assertEqual(entry.active_leases, 0)
                    self.assertEqual(entry.version, version)
                    torch.testing.assert_close(entry.master, engines[0].store.entries[key].master)

    def test_repeated_block_and_accumulation_match_plain_pytorch(self):
        import copy

        torch = self.torch
        model = torch.nn.Linear(3, 3, bias=False)
        reference = copy.deepcopy(model)
        engine, config = self.make_engine(model, streamed=True, repeats=2)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr,
                                     weight_decay=config.weight_decay,
                                     betas=(config.beta1, config.beta2), eps=config.eps)
        for _ in range(2):
            batches = [self.Microbatch(torch.randn(4, 3), torch.randn(4, 3)) for _ in range(2)]
            optimizer.zero_grad(set_to_none=True)
            reference_loss = 0.0
            for batch in batches:
                value = self.loss(reference(reference(batch.input)), batch.target) / 24
                reference_loss += value.detach().item()
                value.backward()
            optimizer.step()
            result = engine.train_step(batches, self.loss, loss_scale=1 / 24)
            self.assertAlmostEqual(result.local_loss, reference_loss, places=5)
            torch.testing.assert_close(engine.store.entries["weight"].master, reference.weight)
            self.assertEqual(engine.store.pool.used_bytes, 0)

    def test_global_gradient_clip_matches_reference(self):
        import copy

        torch = self.torch
        model = torch.nn.Linear(3, 2)
        reference = copy.deepcopy(model)
        engine, config = self.make_engine(model, clip=0.1)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr, weight_decay=config.weight_decay,
                                     betas=(config.beta1, config.beta2), eps=config.eps)
        batch = self.Microbatch(torch.randn(5, 3) * 10, torch.randn(5, 2) * 10)
        self.loss(reference(batch.input), batch.target).backward()
        original_gradients = {name: parameter.grad.clone() for name, parameter in reference.named_parameters()}
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
        optimizer.step()
        engine.train_step([batch], self.loss)
        for name, parameter in reference.named_parameters():
            torch.testing.assert_close(engine.store.entries[name].master, parameter)
            torch.testing.assert_close(engine.store.gradient(name), original_gradients[name])
            torch.testing.assert_close(engine.store.entries[name].optimizer_state["first_moment"],
                                       optimizer.state[parameter]["exp_avg"])

    def test_mixed_cpu_and_bfloat16_device_gradients_share_one_fp32_clip_factor(self):
        import copy

        torch = self.torch
        model = torch.nn.Linear(3, 2)
        reference = copy.deepcopy(model)
        storage = {"weight": ("cpu", "float32"), "bias": ("device", "bfloat16")}
        engine, config = self.make_engine(model, streamed=False, clip=0.1, gradients=storage)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr, weight_decay=config.weight_decay,
                                     betas=(config.beta1, config.beta2), eps=config.eps)
        expected_gradients = {name: torch.zeros_like(parameter, dtype=getattr(torch, storage[name][1]))
                              for name, parameter in reference.named_parameters()}
        batches = [self.Microbatch(torch.randn(3, 3) * 10, torch.randn(3, 2) * 10) for _ in range(2)]
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            self.loss(reference(batch.input), batch.target).backward()
            for name, parameter in reference.named_parameters():
                expected_gradients[name] = (expected_gradients[name].float() + parameter.grad).to(
                    expected_gradients[name].dtype)
        all_gradients = torch.cat([gradient.float().reshape(-1) for gradient in expected_gradients.values()])
        norm = torch.linalg.vector_norm(all_gradients).item()
        self.assertGreater(norm, 0.1)
        coefficient = 0.1 / (norm + 1e-6)
        for name, parameter in reference.named_parameters():
            parameter.grad = expected_gradients[name].float() * coefficient
        optimizer.step()

        engine.train_step(batches, self.loss)
        for name, parameter in reference.named_parameters():
            entry = engine.store.entries[name]
            torch.testing.assert_close(entry.gradient, expected_gradients[name], rtol=0, atol=0)
            torch.testing.assert_close(entry.master, parameter)
            torch.testing.assert_close(entry.optimizer_state["first_moment"], optimizer.state[parameter]["exp_avg"])
            torch.testing.assert_close(entry.optimizer_state["second_moment"], optimizer.state[parameter]["exp_avg_sq"])

    def test_cuda_reduced_bf16_gradient_reaches_fused_cpu_update_in_pinned_storage(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA for native asynchronous gradient D2H")
        model = torch.nn.Linear(2, 2, bias=False)
        engine, config = self.make_engine(model, device="cuda", clip=.25,
                                          gradients={"weight": ("device", "bfloat16")})
        self.addCleanup(engine.store.close)
        weight = torch.nn.Parameter(model.weight.detach().clone())
        reference = torch.optim.AdamW([weight], lr=config.lr, weight_decay=config.weight_decay,
                                      betas=(config.beta1, config.beta2), eps=config.eps)
        batch = self.Microbatch(torch.eye(2), torch.tensor([[0., 1.], [-1., .5]]))
        transfers = []
        copy_gradients = engine.store.copy_cpu_adamw_gradients

        def record_copy(*args, **kwargs):
            transfer = copy_gradients(*args, **kwargs)
            self.assertTrue(all(tensor.is_pinned() for tensor in transfer.host.tensors.values()))
            transfers.append(transfer)
            return transfer

        with patch.object(engine.store, "copy_cpu_adamw_gradients", side_effect=record_copy):
            for step in range(2):
                reference.zero_grad(set_to_none=True)
                self.loss(batch.input @ weight.T, batch.target).backward()
                gradient = weight.grad.bfloat16()
                weight.grad = gradient.float()
                torch.nn.utils.clip_grad_norm_([weight], .25)
                reference.step()
                engine.train_step([batch], self.loss)
                entry = engine.store.entries["weight"]
                torch.testing.assert_close(entry.gradient.cpu(), gradient, rtol=0, atol=0)
                torch.testing.assert_close(entry.master, weight)
                torch.testing.assert_close(entry.optimizer_state["first_moment"], reference.state[weight]["exp_avg"])
                self.assertEqual(len(transfers), step + 1)
                self.assertTrue(transfers[-1].host.released)
                self.assertEqual(engine.store.pool.active_leases, 0)

    def test_cost_annotations_and_staging_validation(self):
        torch = self.torch
        engine, _ = self.make_engine(torch.nn.Linear(2, 2, bias=False))
        graph = engine.compile_step([self.Microbatch(torch.ones(1, 2), torch.zeros(1, 2))], self.loss).graph
        self.assertEqual(graph.tasks["step0/mb0/f0"].estimated_seconds, 0.01)
        self.assertEqual(graph.tasks["step0/mb0/backward"].estimated_seconds, 0.02)
        with self.assertRaises(ValueError):
            self.make_engine(torch.nn.Linear(2, 2, bias=False), capacity=1)

    def test_nonfinite_guard_is_fail_stop_without_committing_master(self):
        torch = self.torch
        engine, _ = self.make_engine(torch.nn.Linear(2, 2, bias=False))
        original = engine.store.entries["weight"].master.clone()
        batch = self.Microbatch(torch.full((1, 2), float("nan")), torch.zeros(1, 2))
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
            with self.assertRaises(FloatingPointError):
                engine.train_step([batch], self.loss)
            fused.assert_not_called()
        self.expected_backend_failures[engine.executor.backend] = FloatingPointError
        torch.testing.assert_close(engine.store.entries["weight"].master, original)
        entry = engine.store.entries["weight"]
        self.assertEqual((entry.optimizer_step, entry.master_version), (0, 0))
        self.assertTrue(all(torch.count_nonzero(state) == 0 for state in entry.optimizer_state.values()))
        self.assertEqual(engine.store.pool.active_leases, 0)
        self.assertEqual(engine.version, 0)
        with self.assertRaises(RuntimeError):
            engine.train_step([batch], self.loss)

    def test_nonfinite_second_microbatch_preserves_published_adamw_state(self):
        torch = self.torch
        engine, _ = self.make_engine(torch.nn.Linear(2, 2, bias=False))
        valid = self.Microbatch(torch.eye(2), torch.zeros(2, 2))
        engine.train_step([valid, valid], self.loss)
        entry = engine.store.entries["weight"]
        self.assertEqual(set(entry.optimizer_state), {"first_moment", "second_moment"})
        self.assertTrue(all(torch.count_nonzero(value) for value in entry.optimizer_state.values()))
        before = {name: value.clone() for name, value in entry.optimizer_state.items()}
        master, published = entry.master.clone(), entry.backing.clone()

        invalid = self.Microbatch(valid.input, torch.full_like(valid.target, float("nan")))
        with self.assertRaises(FloatingPointError):
            engine.train_step([valid, invalid], self.loss)
        self.expected_backend_failures[engine.executor.backend] = FloatingPointError
        torch.testing.assert_close(entry.optimizer_state, before, rtol=0, atol=0)
        torch.testing.assert_close(entry.master, master, rtol=0, atol=0)
        torch.testing.assert_close(entry.backing, published, rtol=0, atol=0)
        self.assertEqual((engine.version, entry.version, entry.master_version, entry.optimizer_step), (1, 1, 1, 1))

    def test_rank_local_numeric_rejection_does_not_close_the_backend(self):
        from tierweave.training.optimizers.norms import accepted_coefficient

        engine, _ = self.make_engine(self.torch.nn.Linear(2, 2, bias=False))
        batch = self.Microbatch(self.torch.ones(1, 2), self.torch.zeros(1, 2))
        backend = engine.executor.backend
        with patch.object(backend, "close", wraps=backend.close) as close:
            with self.assertRaises(FloatingPointError) as error:
                engine.train_step([batch], lambda *_: accepted_coefficient(1.0))
            self.assertIs(type(error.exception), FloatingPointError)
            close.assert_not_called()
        self.expected_backend_failures[backend] = FloatingPointError

    def test_stale_compiled_step_is_rejected(self):
        torch = self.torch
        engine, _ = self.make_engine(torch.nn.Linear(2, 2, bias=False))
        batches = [self.Microbatch(torch.ones(1, 2), torch.zeros(1, 2))]
        stale = engine.compile_step(batches, self.loss)
        engine.train_step(batches, self.loss)
        with self.assertRaises(RuntimeError):
            engine.executor.run(stale.graph, outputs=(stale.result_id,))
        self.expected_backend_failures[engine.executor.backend] = RuntimeError


if __name__ == "__main__":
    unittest.main()
