"""Compile real engine graphs without a tensor runtime; no numerical emulation."""
import sys
import types
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from tierweave.training import EngineConfig, Microbatch, ParameterSpec, TrainingEngine
from tierweave.training.adapters.contracts import Invocation
from tierweave.core import ParallelMesh, ResourceTopology
from tierweave.runtime import Residency


class TensorDescriptor:
    def __init__(self, size=8):
        self.shape = (size, size)
        self.device = types.SimpleNamespace(type="cpu")
        self.dtype = "float32"

    def numel(self):
        return self.shape[0] * self.shape[1]

    def element_size(self):
        return 4


def descriptor_store(keys, *, owner=0, residency=Residency.STREAMED):
    return types.SimpleNamespace(
        rank=0, device=types.SimpleNamespace(type="cpu"),
        pool=types.SimpleNamespace(capacity_bytes=1 << 24),
        entries={key: types.SimpleNamespace(
            spec=ParameterSpec(key, owner_rank=owner, residency=residency, dtype="float32"),
            backing=TensorDescriptor(), gradient=TensorDescriptor(),
            optimizer_state={"momentum": TensorDescriptor()} if owner == 0 else {}, version=0,
        ) for key in keys},
    )


@contextmanager
def compile_only_torch():
    # Only Tensor type checks happen while constructing the graph. No tensor
    # operation is implemented by this stub; executing any action would fail.
    with patch.dict(sys.modules, {"torch": types.SimpleNamespace(Tensor=TensorDescriptor)}):
        yield


def ancestors(graph, key):
    deps = graph.effective_dependencies()
    result = set()
    pending = list(deps[key])
    while pending:
        value = pending.pop()
        if value not in result:
            result.add(value)
            pending.extend(deps[value])
    return result


class EngineGraphTests(unittest.TestCase):
    def build(self, *, shared=False, finite=True, owner=0):
        keys = ("shared",) if shared else ("left", "right")
        store = descriptor_store(keys, owner=owner)
        calls = [Invocation("a", types.SimpleNamespace(parameter_keys=(keys[0],))),
                 Invocation("b", types.SimpleNamespace(parameter_keys=(keys[-1],)))]
        arguments = {}
        if owner:
            groups = types.SimpleNamespace(resolve=lambda name: (types.SimpleNamespace(ranks=(0, 1)), None))
            arguments = {"communicator": types.SimpleNamespace(groups=groups),
                         "parameter_groups": {key: "dense" for key in keys}, "parameter_order": keys}
        engine = TrainingEngine(store, calls, None, config=EngineConfig(
            prefetch_depth=2, optimizer_window=1, check_finite=finite), **arguments)
        with compile_only_torch():
            return engine.compile_step([Microbatch(TensorDescriptor()) for _ in range(3)], lambda x, y: None)

    def test_both_residency_paths_compile_without_hidden_cycles(self):
        plan = self.build()
        plan.graph.validate()
        self.assertIn(plan.result_id, plan.graph.topological_order(include_communication=True))

    def test_shared_weight_update_waits_for_every_use_and_release(self):
        plan = self.build(shared=True)
        deps = ancestors(plan.graph, "step0/optimizer/shared/apply")
        for microbatch in range(3):
            for index in range(2):
                compute = f"b{index}" if index else "backward"
                self.assertIn(f"step0/mb{microbatch}/{compute}", deps)
                self.assertIn(f"step0/mb{microbatch}/f{index}/release", deps)
                self.assertIn(f"step0/mb{microbatch}/b{index}/release", deps)

    def test_global_acceptance_precedes_every_master_commit(self):
        plan = self.build()
        for key in ("left", "right"):
            self.assertIn("step0/accept_gradients", ancestors(plan.graph, f"step0/optimizer/{key}/apply"))
        self.assertIn("step0/reduce/right", ancestors(plan.graph, "step0/accept_gradients"))

    def test_prefetch_window_releases_before_reusing_slot(self):
        plan = self.build()
        self.assertIn("step0/mb0/f0/release", ancestors(plan.graph, "step0/mb0/b1/stage"))
        self.assertIn("step0/publish/right/commit", ancestors(plan.graph, "step0/optimizer/left/stage"))

    def test_next_microbatch_input_can_prefetch_during_current_compute(self):
        plan = self.build()
        deps = ancestors(plan.graph, "step0/mb1/input_stage")
        self.assertIn("step0/mb0/f0", deps)
        self.assertNotIn("step0/mb0/backward", deps)

    def test_nonowner_never_schedules_an_optimizer(self):
        plan = self.build(owner=1)
        self.assertFalse(any("/optimizer/" in key for key in plan.graph.tasks))
        self.assertEqual([call.operation for call in plan.manifest],
                         ["reduce", "reduce", "all_reduce_max", "broadcast", "broadcast"])

    def test_optional_finite_fence_is_explicit(self):
        plan = self.build(finite=False)
        self.assertNotIn("step0/accept_gradients", plan.graph.tasks)
        self.assertNotIn("step0/global_statistics", plan.graph.tasks)

    def test_dp_only_certificate_covers_mesh_topology(self):
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=2,
            topology=ResourceTopology.from_hosts({0: 0, 1: 1}))
        other = replace(mesh, topology=ResourceTopology.from_hosts({0: 0, 1: 0}))
        self.assertEqual(mesh.groups(), other.groups())
        plans = []
        for selected in (mesh, other):
            group = selected.group_for_rank("dense_dp", 0)
            communicator = types.SimpleNamespace(groups=types.SimpleNamespace(
                mesh=selected, rank=0, resolve=lambda name: (group, None)))
            engine = TrainingEngine(descriptor_store(("weight",)),
                (Invocation("block", types.SimpleNamespace(parameter_keys=("weight",))),), None,
                communicator=communicator, parameter_groups={"weight": group.name},
                parameter_order=("weight",))
            with compile_only_torch():
                plans.append(engine.compile_step((Microbatch(TensorDescriptor()),), lambda *_: None))
        self.assertIsNone(plans[0].pipeline_plan)
        self.assertNotEqual(plans[0].certificate, plans[1].certificate)


if __name__ == "__main__":
    unittest.main()
