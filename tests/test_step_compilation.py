"""Compilation ownership and old public contracts survive engine extraction."""
import gc
import pickle
import unittest
import weakref

from tierweave.training import contracts
from tierweave.training import engine as engine_module
from tierweave.training import Microbatch

from test_training_plan_cache import TensorMetadata, metadata_engine
from test_vpp_engine import compile_engines, description


class _Payload:
    pass


class _Loss:
    def __call__(self, *_):
        raise AssertionError("Metadata compilation must not evaluate the loss")


class StepCompilationTests(unittest.TestCase):
    def test_legacy_engine_import_and_pickle_globals_remain_available(self):
        for name in ("Microbatch", "EngineConfig", "PipelineConfig", "CompiledStep", "StepResult"):
            with self.subTest(name=name):
                current = getattr(contracts, name)
                self.assertIs(getattr(engine_module, name), current)
                legacy_global = f"ctierweave.training.engine\n{name}\n.".encode()
                self.assertIs(pickle.loads(legacy_global), current)
        config = contracts.EngineConfig(prefetch_depth=3, max_grad_norm=0.5)
        self.assertEqual(pickle.loads(pickle.dumps(config)), config)

    def test_compiled_actions_do_not_own_the_engine(self):
        engine, store, _ = metadata_engine()
        engine_ref = weakref.ref(engine)
        plan = engine.compile_step((Microbatch(TensorMetadata()),), _Loss(),
                                   capture_external_stream=False)
        del engine
        gc.collect()
        self.assertIsNone(engine_ref())
        self.assertIsNotNone(store)
        plan.graph.validate()

    def test_dynamic_pipeline_actions_do_not_retain_compile_inputs(self):
        engines, _ = compile_engines(description(retain=True, cpu_grad=True))
        templates = []
        for engine in engines.values():
            stage = engine.pipeline_layout.topology.stage_of(engine.store.rank)
            payload, target, loss = _Payload(), _Payload(), _Loss()
            refs = tuple(weakref.ref(value) for value in (payload, target, loss))
            batches = tuple(Microbatch(payload if stage == 0 else None,
                                       target if stage == 1 else None) for _ in range(4))
            templates.append(engine._compile_step(
                batches, loss if stage == 1 else None, loss_scale=1.0,
                capture_external_stream=False, phase="default", dynamic_step=True,
            ))
            del batches, payload, target, loss
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs))
        self.assertTrue(all(plan.graph.tasks for plan in templates))


if __name__ == "__main__":
    unittest.main()
