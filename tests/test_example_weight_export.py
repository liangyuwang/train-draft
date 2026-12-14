"""Protect example training inputs and publish only complete weight exports."""
from contextlib import redirect_stderr
import importlib.util
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref


class ExportPathTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / "teacher"
        self.step = self.run / "step_00000003"
        (self.step / "data").mkdir(parents=True)
        for file in (self.run / "config.json", self.run / "latest.json",
                     self.step / "manifest.json", self.step / "data" / ".metadata"):
            file.write_bytes(b"original")
        (self.run / "latest.json").write_text(json.dumps({
            "format": "tierweave.training.checkpoint", "format_version": 2, "step": 3, "checkpoint": self.step.name,
        }))

    def test_checkpoint_metadata_steps_and_directory_aliases_are_reserved(self):
        from examples.outputs import weight_export_path

        alias = self.root / "alias"
        alias.symlink_to(self.step, target_is_directory=True)
        for path in (self.run / "config.json", self.run / "LATEST.json", self.run / "manifest.json",
                     self.step / "manifest.json",
                     alias / "data" / "extra.pt", self.run / "Step_00000004" / "weights.pt",
                     self.step / "data" / ".metadata", self.step / "data" / ".." / "extra.pt"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "save-weights"):
                weight_export_path(path)
        self.assertFalse((self.run / "Step_00000004").exists())
        output = self.root / "exports" / "weights.pt"
        self.assertEqual(weight_export_path(output), output.resolve())
        self.assertFalse(output.parent.exists())

    def test_linked_checkpoint_storage_remains_protected_by_its_real_path(self):
        from examples.outputs import weight_export_path

        data, shard = self.root / "storage", self.root / "shard"
        shard.write_bytes(b"teacher")
        (self.step / "data").rename(data)
        (self.step / "data").symlink_to(data, target_is_directory=True)
        (data / "payload").symlink_to(shard)
        # GRPO may not have a teacher input identifying this step.
        with self.assertRaisesRegex(ValueError, "save-weights"):
            weight_export_path(self.step / "data" / "nested" / "extra")
        for checkpoint in (self.run, self.step):
            for path in (data / "nested" / "extra", shard):
                with self.subTest(checkpoint=checkpoint, path=path), self.assertRaisesRegex(ValueError, "save-weights"):
                    weight_export_path(path, (checkpoint,))
        self.assertFalse((data / "nested").exists())

    def test_run_metadata_remains_reserved_without_a_latest_pointer(self):
        from examples.outputs import weight_export_path

        # A completed step remains usable if publishing latest.json failed.
        run = self.root / "partial"
        run.mkdir()
        self.step.rename(run / self.step.name)
        (run / "config.json").write_text("{}")
        for directory in (self.run, run):
            for name in ("config.json", "latest.json", "manifest.json", "MANIFEST.json/actor.pt"):
                with self.subTest(directory=directory, name=name), self.assertRaisesRegex(ValueError, "save-weights"):
                    weight_export_path(directory / name)
            for name in ("student.pt", "exports/config.json"):
                output = directory / name
                self.assertEqual(weight_export_path(output), output.resolve())
            self.assertFalse((directory / "MANIFEST.json").exists())

    def test_unrelated_metadata_does_not_reserve_an_export_directory(self):
        from examples.outputs import weight_export_path

        (self.root / ".metadata").write_text("unrelated")
        output = self.root / "weights.pt"
        self.assertEqual(weight_export_path(output), output.resolve())

    def test_physical_storage_under_a_nonstandard_name_is_protected(self):
        from examples.outputs import weight_export_path

        storage = self.root / "storage"
        self.step.rename(storage)
        self.step.symlink_to(storage, target_is_directory=True)
        data = storage / "data"
        (data / "shard.distcp").write_bytes(b"weights")
        for path in (self.step / "manifest.json", storage / "manifest.json", data / "another" / "weights.pt"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "save-weights"):
                weight_export_path(path)
        self.assertFalse((data / "another").exists())

    def test_file_identity_linked_outputs_and_normal_replacement(self):
        from examples.outputs import weight_export_path

        source = self.root / "model.pt"
        source.write_bytes(b"source")
        output = self.root / "student.pt"
        output.write_bytes(b"old weights")
        self.assertEqual(weight_export_path(output, (source,)), output.resolve())
        linked = self.root / "linked"
        linked.hardlink_to(source)
        symbolic = self.root / "symbolic"
        symbolic.symlink_to(output)
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "absent")
        for path in (source, linked, symbolic, dangling, self.root):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "save-weights"):
                weight_export_path(path, (source,))
        with self.assertRaisesRegex(ValueError, "save-weights"):
            weight_export_path(output, (symbolic,))

    def test_grpo_protects_role_and_model_json_after_cli_overrides(self):
        from examples.grpo import train

        model = self.root / "model.json"
        model.write_text("{}")
        roles = self.root / "roles.json"
        roles.write_text(json.dumps({"grpo": {"model_config": str(model), "save_weights": str(model)}}))
        for extra in ([], ["--save-weights", str(roles)]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                train.parse_args(["--config", str(roles), *extra])
        output = self.root / "student.pt"
        args = train.parse_args(["--config", str(roles), "--save-weights", str(output)])
        self.assertEqual(args.save_weights, output)
        self.assertFalse(output.exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_opd_rejects_teacher_run_step_and_explicit_input_files_before_training(self):
        from examples.opd import train

        roles = self.root / "roles.json"
        roles.write_text("{}")
        teacher, student = self.root / "teacher.json", self.root / "student.json"
        arguments = ["--config", str(roles), "--teacher-model-config", str(teacher),
                     "--student-model-config", str(student), "--data-dir", str(self.root)]
        for checkpoint in (self.run, self.step):
            for output in (self.run / "config.json", self.run / "latest.json", self.step / "data" / "extra",
                           roles, teacher, student, self.root / "train.bin", self.root / "val.bin",
                           self.root / "meta.json"):
                with self.subTest(checkpoint=checkpoint, output=output), redirect_stderr(StringIO()), \
                        self.assertRaises(SystemExit):
                    train.parse_args([*arguments, "--teacher-checkpoint", str(checkpoint),
                                      "--save-weights", str(output)])
        self.assertEqual((self.run / "config.json").read_bytes(), b"original")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AtomicExportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from examples.weight_handoff import Snapshot
        from tierweave.orchestration.weight_handoff import Source
        from tierweave.resharding import Layout, Shard, Slot, TensorLayout
        from tierweave.runtime.weights import WeightSpec, WeightStore

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "student.pt"
        self.torch = torch
        self.weights = WeightStore("cpu")
        self.weights.register(WeightSpec("weight", dtype="float32"), torch.arange(3).float())
        layout = TensorLayout(("weight", "weight"), (3,), "float32", (Shard.full((3,), (Slot(0, "weight"),)),))
        self.snapshot = Snapshot(Source(self.weights, Layout((layout,))), None)

    def test_writer_failure_releases_gathered_weights_even_with_a_live_traceback(self):
        references = []

        def fail(values, stream):
            references.append(weakref.ref(values["weight"]))
            stream.write(b"partial")
            raise OSError("write failed")

        with patch.object(self.torch, "save", new=fail):
            try:
                self.snapshot.save(0, self.output, 0)
            except OSError as error:
                self.assertEqual(str(error), "write failed")
                self.assertIsNone(references[0]())
            else:
                self.fail("Write failure did not reach the trainer")
        self.assertEqual(list(self.output.parent.iterdir()), [])
        self.weights.require_drained()

    def test_recheck_after_gather_and_before_atomic_replacement(self):
        source = self.output.parent / "teacher.pt"
        source.write_bytes(b"teacher")
        copy = self.snapshot.copy

        def changed_destination(*args):
            values = copy(*args)
            self.output.symlink_to(source)
            return values

        with patch.object(self.snapshot, "copy", side_effect=changed_destination), self.assertRaisesRegex(
                ValueError, "save-weights"):
            self.snapshot.save(0, self.output, 0)
        self.assertEqual(source.read_bytes(), b"teacher")
        self.assertTrue(self.output.is_symlink())
        self.weights.require_drained()

    def test_replacement_failure_keeps_previous_export(self):
        self.output.write_bytes(b"previous")
        with patch("os.replace", side_effect=OSError("replacement failed")), self.assertRaisesRegex(
                OSError, "replacement failed"):
            self.snapshot.save(0, self.output, 0)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
        self.weights.require_drained()

    def test_directory_sync_failure_reports_error_with_complete_new_export(self):
        self.output.write_bytes(b"previous")
        with patch("os.fsync", side_effect=[None, OSError("directory sync failed")]), self.assertRaisesRegex(
                OSError, "directory sync failed"):
            self.snapshot.save(0, self.output, 0)
        restored = self.torch.load(self.output, weights_only=True, map_location="cpu")
        self.torch.testing.assert_close(restored["weight"], self.torch.arange(3).float())
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
        self.weights.require_drained()
