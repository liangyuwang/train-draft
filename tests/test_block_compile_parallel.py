"""Compiled communicating blocks preserve native protocols and current weights."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _context(call, phase):
    from tierweave.core.graph import Lane, TaskContext

    return TaskContext(phase, {}, None, lane=Lane.COMPUTE, communication_order=0,
                       fused=call.plan.contract(phase))


class _Sink:
    def __init__(self, version):
        self.version = version
        self.gradients = {}

    def parameter_version(self, key):
        return self.version

    def accumulate(self, key, value):
        assert key not in self.gradients, "A parameter gradient was submitted twice"
        self.gradients[key] = value


def _compiled_backward(output):
    # Observe actual AOTAutograd execution, rather than treating an enabled flag
    # or a successful eager fallback as proof that a graph was compiled.
    pending = [output.grad_fn]
    seen = set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if type(node).__name__ == "CompiledFunctionBackward":
            return True
        pending.extend(child for child, _ in node.next_functions)
    return False


def _fullgraph(rank, group, handle):
    import torch
    from torch.distributed.nn.functional import all_reduce
    from tierweave.runtime.weights import WeightLease
    from tierweave.training.adapters import gpt_invocations, make_parallel_invocation_factory

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((3, 3), -10.0))
            self.parallel_group = group
            self.parallel_process_group = handle
            self.parallel_signature = "test.compiled_projection.sum.v1"

        def forward(self, hidden):
            return all_reduce(hidden @ self.weight, group=self.parallel_process_group)

    def values(member, version):
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 10 + member * .3 + version * .1
        w = torch.arange(9, dtype=torch.float32).reshape(3, 3) / 20 + member * .07 + version * .2
        dy = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 13 + member * .2
        return x, w, dy

    for policy in ("retain", "recompute"):
        module = Projection()
        original = module.weight
        call, = gpt_invocations(module, activation_policy=policy,
            invocation_factory=make_parallel_invocation_factory(),
            compile_options={"backend": "aot_eager", "fullgraph": True})
        contracts = tuple(call.plan.contract(phase) for phase in ("forward", "backward"))
        for version in range(2):
            x, weight, dy = values(rank, version)
            lease = WeightLease({"weight": weight}, ("weight",), version)
            sink = _Sink(version)
            forward_context = _context(call, "forward")
            record = call.block.forward(x, lease, version, context=forward_context)
            if policy == "retain":
                assert _compiled_backward(record.graph_output), "Full graph did not execute AOTAutograd"
            members = [values(member, version) for member in group.ranks]
            expected = sum(member_x @ member_w for member_x, member_w, _ in members)
            torch.testing.assert_close(record.output, expected)
            backward_context = _context(call, "backward")
            dx = call.block.backward(record, dy, lease, sink, context=backward_context)
            summed_dy = sum(member_dy for _, _, member_dy in members)
            torch.testing.assert_close(dx, summed_dy @ weight.T)
            torch.testing.assert_close(sink.gradients["weight"], x.T @ summed_dy)
            assert module.weight is original
            assert forward_context.retained == [module, group, handle]
            assert backward_context.retained == [module, group, handle]
            assert contracts == tuple(call.plan.contract(phase) for phase in ("forward", "backward"))
            record.release()
            lease.released = True
            lease.tensors.clear()
            weight.fill_(float("nan"))  # A later epoch must not read this retired storage.


def _native_tp(rank, group, handle):
    import torch
    from tierweave.core import TensorSpec
    from tierweave.modeling.gpt import GPTConfig, build_tensor_parallel_attention
    from tierweave.runtime.weights import WeightLease
    from tierweave.training.adapters import gpt_invocations, make_parallel_invocation_factory

    config = GPTConfig(vocab_size=11, hidden_size=8, num_heads=4, num_layers=1,
                       intermediate_size=16, max_seq_len=8, bias=True)
    for policy in ("retain", "recompute"):
        torch.manual_seed(51 + rank)
        module = build_tensor_parallel_attention(config, group, handle, sequence_parallel=False,
                                                  input_spec=TensorSpec((2, 4, 8), "float32"))
        factory = make_parallel_invocation_factory()
        eager, = gpt_invocations(module, activation_policy=policy, invocation_factory=factory)
        # The installed Torch version may graph-break on component admission
        # checks. Partial compilation is explicit and must preserve every guard.
        compiled, = gpt_invocations(module, activation_policy=policy, invocation_factory=factory,
                                    compile_options={"backend": "aot_eager", "fullgraph": False})
        assert eager.communication == compiled.communication
        original = dict(module.named_parameters())
        source = {key: parameter.detach().clone() for key, parameter in original.items()}
        for version in range(2):
            torch.manual_seed(170 + version)
            x, dy = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
            results = []
            for call in (eager, compiled):
                tensors = {key: value.clone() + version * .05 for key, value in source.items()}
                lease = WeightLease(tensors, tuple(tensors), version)
                sink = _Sink(version)
                record = call.block.forward(x, lease, version, context=_context(call, "forward"))
                if call is compiled and policy == "retain":
                    assert _compiled_backward(record.graph_output), "Partial path executed no compiled graph"
                output = record.output.clone()
                dx = call.block.backward(record, dy, lease, sink, context=_context(call, "backward"))
                results.append((output, dx, sink.gradients))
                assert all(module.get_parameter(key) is value for key, value in original.items())
                record.release()
                lease.released = True
                lease.tensors.clear()
                for value in tensors.values():
                    value.fill_(float("nan"))
            torch.testing.assert_close(results[1][0], results[0][0], rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(results[1][1], results[0][1], rtol=3e-5, atol=3e-6)
            assert results[0][2].keys() == results[1][2].keys()
            for key in results[0][2]:
                torch.testing.assert_close(results[1][2][key], results[0][2][key], rtol=3e-5, atol=3e-6)


def _worker(rank, rendezvous, mode):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        group = GroupSpec("tp", "module", (0, 1))
        (_fullgraph if mode == "fullgraph" else _native_tp)(rank, group, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class BlockCompileParallelTests(unittest.TestCase):
    def test_fullgraph_collective_current_weights_and_gradients(self):
        self._run_workers("fullgraph")

    def test_existing_native_tp_explicit_partial_compilation(self):
        self._run_workers("native_tp")

    def _run_workers(self, mode):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="tierweave-compile-parallel-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_block_compile_parallel", "worker",
                 str(rank), rendezvous, mode], cwd=root,
                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                results = [worker.communicate(timeout=100)[0] for worker in workers]
                self.assertTrue(all(worker.returncode == 0 for worker in workers), "\n".join(results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
