"""CPU optimizer transfer windows follow declared tails, not algorithm names."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from tierweave.training.state.layout import BucketLayout
from tierweave.core import GroupSpec, ParameterRegion
from tierweave.training.optimizers import AdamWOptimizer, OptimizerConfig, catalog, get_optimizer
from tierweave.training.optimizers.registry import cpu_update_route
from tierweave.training.state.buffers import buffer_slot_bytes, buffer_slot_layouts, plan_buffer_slots
from tierweave.training.state.optimizer_buckets import cpu_adamw_split, plan_cpu_optimizer_work
from tierweave.training.state.ownership import OptimizerOwnership


def bucket(identifier, items):
    parameters, plans, regions = {}, {}, []
    offset = 0
    for key, numel, config in items:
        shape = (2, numel // 2)
        plan = get_optimizer(config).plan(shape, config)
        parameters[key] = (numel, "bfloat16", "streamed", plan.state_names)
        plans[key] = plan
        regions.append(ParameterRegion(key, offset, numel, shape))
        offset += numel
    descriptor = BucketLayout(identifier, tuple(parameters), "replicas", 0, 0,
        "bfloat16", "streamed", offset, tuple(regions), gradient_residency="cpu")
    return parameters, plans, descriptor


def layouts(parameters, plans, buckets, *, rank=0, window=2):
    return buffer_slot_layouts(parameters, buckets, rank, 1, window,
                               optimizer_plans=plans)


class OptimizerTransferPlanTests(unittest.TestCase):
    def test_cpu_routes_are_admitted_once_per_kind_and_survive_subsets(self):
        adamw, muon = OptimizerConfig(kind="adamw"), OptimizerConfig(orthogonal_dtype="bfloat16")
        configs = {"a": adamw, "b": muon, "c": adamw, "d": muon}
        params, plans, source = bucket("mixed", tuple((k, 8, c) for k, c in configs.items()))
        with patch("tierweave.training.state.optimizer_buckets.cpu_update_route", wraps=cpu_update_route) as resolve:
            work = plan_cpu_optimizer_work((source,), 0, configs.get)
            self.assertEqual(resolve.call_count, 2)
            self.assertEqual([(w.keys, w.route) for w in work],
                             [(("a", "c"), "direct"), (("b", "d"), "transform")])
            self.assertEqual(work[1].subset(("d",), id="part").route, "transform")
            resolve.side_effect = AssertionError("unexpected route discovery")
            self.assertEqual(plan_cpu_optimizer_work((source,), 0, configs.get, compiled=True), ())
            host, device = buffer_slot_layouts(params, (source,), 0, 1, 2, optimizer_plans=plans,
                                                optimizer_configs=configs, cpu_optimizer_work=work)
        for layout in (host, device):
            self.assertEqual(layout["optimizer_transform_in"], ({"bfloat16": 16}, 2))
            self.assertEqual(layout["optimizer_transform_out"], ({"float32": 16}, 2))

    def test_direct_route_requires_the_live_registered_commit(self):
        config = OptimizerConfig(kind="adamw")
        _, _, source = bucket("gradient", (("weight", 4, config),))
        algorithm = get_optimizer(config)
        for change in (patch.dict(catalog._algorithms, {config.kind: AdamWOptimizer()}),
                       patch.object(algorithm, "apply_master_", wraps=algorithm.apply_master_)):
            with change:
                self.assertEqual(plan_cpu_optimizer_work((source,), 0, lambda _: config), ())
                self.assertEqual(cpu_adamw_split(source, lambda _: config), (None, source))
            self.assertEqual(cpu_adamw_split(source, lambda _: config), (source, None))

    def test_builtin_and_extension_share_original_window_when_two_pools_do_not_fit(self):
        from tierweave.training.optimizers import MuonOptimizer

        class Extension(MuonOptimizer):
            kind = "test.work_budget.custom"

        with patch.dict(catalog._algorithms, {Extension.kind: Extension()}):
            configs = {"builtin": OptimizerConfig(), "extension": OptimizerConfig(kind=Extension.kind)}
            params, plans, buckets = {}, {}, []
            for key, config in configs.items():
                entries, algorithms, layout = bucket(key, ((key, 32, config),))
                params.update(entries)
                plans.update(algorithms)
                buckets.append(layout)
            host, device = layouts(params, plans, buckets)
            budget = buffer_slot_bytes(host)
            limited = plan_buffer_slots(params, buckets, 0, 1, 2, (), max_pinned_bytes=budget,
                                        optimizer_configs=configs, optimizer_plans=plans)
            self.assertEqual(limited.optimizer_work, ())
            self.assertEqual(limited.layouts, (host, device))
            roomy = plan_buffer_slots(params, buckets, 0, 1, 2, (), max_pinned_bytes=budget * 2,
                                      optimizer_configs=configs, optimizer_plans=plans)
            self.assertEqual([work.keys for work in roomy.optimizer_work], [("builtin",)])
            self.assertIn("cpu_muon_in", roomy.layouts[0])

    def test_work_target_counts_fp32_elements_and_keeps_oversized_matrices_whole(self):
        config = OptimizerConfig()
        _, _, source = bucket("gradient", tuple((key, n, config) for key, n in
                              (("a", 4), ("b", 4), ("big", 12), ("c", 2))))
        groups = plan_cpu_optimizer_work((source,), 0, lambda _: config, target_bytes=32)
        self.assertEqual([g.keys for g in groups], [("a", "b"), ("big",), ("c",)])
        self.assertEqual([g.numel for g in groups], [8, 12, 2])
        self.assertEqual([r.offset_elements for g in groups for r in g.regions], [0, 4, 0, 0])
        self.assertTrue(all(g.source_buckets == ("gradient",) for g in groups))

    def test_overridden_muon_commit_keeps_the_source_update_order(self):
        config = OptimizerConfig()
        _, _, source = bucket("mixed", (("matrix", 4, config), ("bias", 2, OptimizerConfig(kind="adamw"))))
        configs = {"matrix": config, "bias": OptimizerConfig(kind="adamw")}
        muon = get_optimizer(config)
        with patch.object(muon, "apply_master_", wraps=muon.apply_master_):
            self.assertEqual(plan_cpu_optimizer_work((source,), 0, configs.get), ())

    def test_work_respects_stage_group_and_owner_domain_and_leaves_custom_buckets_intact(self):
        from tierweave.training.optimizers import MuonOptimizer

        class CustomMuon(MuonOptimizer):
            kind = "test.work_plan.custom"

        config = OptimizerConfig()
        replicas = tuple(OptimizerOwnership(GroupSpec(f"shard/{i}", "optimizer_shard", (i,)), i)
                         for i in (0, 1))
        def source(name, **placement):
            _, _, layout = bucket(name, ((name, 4, config),))
            return replace(layout, **placement)

        _, _, custom = bucket("mixed", (("builtin", 4, config), ("extension", 4, config)))
        sources = (source("first"), source("stage", stage=1), source("group", group="expert"),
                   source("replicas", optimizer_owners=replicas), source("other_owner", owner_rank=1),
                   custom, source("last"))
        with patch.dict(catalog._algorithms, {CustomMuon.kind: CustomMuon()}):
            extension = OptimizerConfig(kind=CustomMuon.kind)
            result = plan_cpu_optimizer_work(sources, 0, lambda k: extension if k == "extension" else config)
        self.assertEqual([(g.keys, g.replicated) for g in result], [
            (("first", "last"), False), (("stage",), False), (("group",), False), (("replicas",), True)])

    def test_mixed_bucket_only_transfers_declared_tail_parameters(self):
        parameters, plans, descriptor = bucket("mixed", (
            ("bf16", 4, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("fp32", 6, OptimizerConfig(orthogonal_dtype="float32")),
            ("adam", 8, OptimizerConfig(kind="adamw")),
        ))
        host, device = layouts(parameters, plans, (descriptor,))
        self.assertEqual(host["optimizer_transform_in"], ({"bfloat16": 4, "float32": 6}, 2))
        self.assertEqual(host["optimizer_transform_out"], ({"float32": 10}, 2))
        self.assertEqual(device["optimizer_transform_in"], host["optimizer_transform_in"])
        self.assertEqual(device["optimizer_transform_out"], host["optimizer_transform_out"])
        self.assertEqual(buffer_slot_bytes({"in": host["optimizer_transform_in"]}), 64)

    def test_reused_windows_take_bucket_maxima_independently_per_dtype(self):
        first, first_plans, one = bucket("one", (
            ("a", 4, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("b", 6, OptimizerConfig()),
        ))
        second, second_plans, two = bucket("two", (
            ("c", 10, OptimizerConfig(orthogonal_dtype="bfloat16")),
            ("d", 2, OptimizerConfig()),
        ))
        host, _ = layouts({**first, **second}, {**first_plans, **second_plans}, (one, two))
        self.assertEqual(host["optimizer_transform_in"], ({"bfloat16": 10, "float32": 6}, 2))
        self.assertEqual(host["optimizer_transform_out"], ({"float32": 12}, 2))

    def test_momentum_and_matrix_phases_do_not_imply_a_device_tail(self):
        parameters, plans, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        # All phases can execute on CPU; absence of the split is authoritative.
        plans["weight"] = replace(plans["weight"], cpu_offload_boundary=None)
        self.assertIn("momentum", plans["weight"].state_names)
        host, device = layouts(parameters, plans, (descriptor,))
        for result in (host, device):
            self.assertNotIn("optimizer_transform_in", result)
            self.assertNotIn("optimizer_transform_out", result)

    def test_owner_requires_explicit_matching_plans(self):
        parameters, plans, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        for absent in (None, {}):
            with self.subTest(absent=absent), self.assertRaisesRegex(ValueError, "explicit plan"):
                layouts(parameters, absent, (descriptor,))
        wrong_state = {"weight": (*parameters["weight"][:3], ("unrelated",))}
        with self.assertRaisesRegex(ValueError, "state schema"):
            layouts(wrong_state, plans, (descriptor,))
        with self.assertRaisesRegex(ValueError, "unknown local"):
            layouts(parameters, {**plans, "missing": plans["weight"]}, (descriptor,))
        wrong_shape = {"weight": get_optimizer(OptimizerConfig()).plan((3, 2), OptimizerConfig())}
        with self.assertRaisesRegex(ValueError, "parameter shape"):
            layouts(parameters, wrong_shape, (descriptor,))

    def test_nonowner_needs_no_optimizer_plan_or_transform_scratch(self):
        parameters, _, descriptor = bucket("cpu", (("weight", 6, OptimizerConfig()),))
        host, device = layouts(parameters, None, (descriptor,), rank=1)
        for result in (host, device):
            self.assertNotIn("optimizer_transform_in", result)
            self.assertNotIn("optimizer_transform_out", result)


if __name__ == "__main__":
    unittest.main()
