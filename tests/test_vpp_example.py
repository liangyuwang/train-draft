"""CLI/layout coverage for the runnable VPP example; no tensor runtime needed."""
from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import patch

from examples.train_pipeline_offload import _arguments, _chunk_registry, _parallel_mesh, _registry
from tierweave.core import ParallelMesh


def arguments(*options):
    with patch("sys.argv", ["train_pipeline_offload", "--gpus-per-node", "1", *options]):
        return _arguments()


class VirtualPipelineExampleTests(unittest.TestCase):
    def test_default_preserves_two_physical_stages_and_no_chunk_registry(self):
        args = arguments()
        mesh = ParallelMesh(2, 1, 2)
        self.assertEqual(args.virtual_chunks, 1)
        self.assertEqual(args.stages, 2)
        self.assertEqual(args.widths, (16, 20, 24))
        self.assertEqual(_chunk_registry(args, mesh), ())
        self.assertEqual({item.stage for item in _registry(args, mesh).placements}, {0, 1})

    def test_virtual_stages_keep_physical_replica_groups_and_whole_parameters(self):
        args = arguments("--virtual-chunks", "2", "--residency", "resident,streamed,mixed,resident")
        mesh = ParallelMesh(4, 1, 2)
        layout = _registry(args, mesh)
        groups = {group.name: group for group in mesh.groups()}
        self.assertEqual(args.stages, 4)
        self.assertEqual(len(args.widths), 5)
        self.assertEqual(len(args.activation_policies), 8)
        self.assertEqual(len(layout.placements), 16)
        for parameter in layout.placements:
            self.assertEqual({mesh.stage_of(rank) for rank in groups[parameter.group].ranks},
                             {parameter.stage % 2})
            self.assertIn(parameter.owner_rank, groups[parameter.group].ranks)
        chunks = _chunk_registry(args, mesh)
        for rank in range(4):
            physical = mesh.stage_of(rank)
            self.assertEqual(chunks[rank], tuple(tuple(f"stage{stage}.block{index}" for index in range(2))
                                                 for stage in (physical, physical + 2)))

    def test_invalid_virtual_counts_microbatch_groups_and_logical_shapes_fail_early(self):
        invalid = (("--virtual-chunks", "0"),
                   ("--virtual-chunks", "2", "--microbatches", "3"),
                   ("--virtual-chunks", "2", "--widths", "4,4,4"),
                   ("--virtual-chunks", "2", "--residency", "resident,streamed"),
                   ("--virtual-chunks", "2", "--activation-policy", "retain,recompute"))
        for options in invalid:
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(*options)

    def test_single_host_four_gpu_pp4_vpp2_has_no_node_count_constraint(self):
        args = arguments("--gpus-per-node", "4", "--pp", "4", "--virtual-chunks", "2")
        mesh = _parallel_mesh(args, 4)
        self.assertEqual(mesh.dense_dp_degree, 1)
        self.assertEqual(mesh.pp_degree, 4)
        self.assertEqual(dict(mesh.rank_hosts), {rank: 0 for rank in range(4)})
        self.assertEqual([mesh.stage_of(rank) for rank in range(4)], [0, 1, 2, 3])
        self.assertEqual(mesh.pipeline_paths[0].ranks, (0, 1, 2, 3))
        chunks = _chunk_registry(args, mesh)
        for rank in range(4):
            self.assertEqual(chunks[rank], ((f"stage{rank}.block0", f"stage{rank}.block1"),
                                           (f"stage{rank + 4}.block0", f"stage{rank + 4}.block1")))
        layout = _registry(args, mesh)
        self.assertEqual({placement.stage for placement in layout.placements}, set(range(8)))
        self.assertEqual(dict(layout.rank_hosts), dict(mesh.rank_hosts))

    def test_logical_dp_is_world_over_pp_independently_of_physical_hosts(self):
        for per_host in (1, 2, 4):
            with self.subTest(per_host=per_host):
                args = arguments("--gpus-per-node", str(per_host), "--pp", "2")
                mesh = _parallel_mesh(args, 4)
                self.assertEqual(mesh.dense_dp_degree, 2)
                self.assertEqual(tuple(path.ranks for path in mesh.pipeline_paths), ((0, 1), (2, 3)))
                self.assertEqual(mesh.group_for_rank("dense_dp", 0).ranks, (0, 2))
                self.assertEqual(dict(mesh.rank_hosts), {rank: rank // per_host for rank in range(4)})

    def test_world_must_fit_both_logical_pipeline_and_declared_host_size(self):
        for options in (("--gpus-per-node", "3"), ("--pp", "3")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
                _parallel_mesh(arguments(*options), 4)


if __name__ == "__main__":
    unittest.main()
