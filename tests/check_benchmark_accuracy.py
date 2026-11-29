#!/usr/bin/env python3
"""Host-only regression of benchmark CLI and actual preflight/control flow.

Uses Python stdlib runtime adapters and injected diagnostic outcomes. No torch,
FLA or GPU kernels execute; temporary synthetic reports are deleted. Numeric
metric arithmetic is separately covered by check_accuracy_metrics.py.
"""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout, redirect_stderr
import gc
import importlib.machinery
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from shared_gdn_cuda.torch import benchmark


class Tensor:
    live = weakref.WeakSet()

    def __init__(self, shape, signature, dtype="float32", owner=None, decoded=False):
        self.shape = tuple(shape)
        self.signature, self.dtype, self.owner = signature, dtype, owner
        self.decoded = decoded
        self.device = "cuda:0"
        self.requires_grad = False
        self.live.add(self)

    @property
    def ndim(self):
        return len(self.shape)

    def contiguous(self):
        return self

    def __getitem__(self, indices):
        if not isinstance(indices, tuple): indices = (indices,)
        shape = tuple(size for i, size in enumerate(self.shape)
                      if i >= len(indices) or not isinstance(indices[i], int))
        key = tuple(('slice', value.start, value.stop, value.step) if isinstance(value, slice) else value
                    for value in indices)
        return Tensor(shape, ('slice', self.signature, key), self.dtype, self.owner, self.decoded)

    def copy(self, dtype=None):
        return Tensor(self.shape, self.signature, dtype or self.dtype, self.owner, self.decoded)

    def detach(self):
        return self.copy()

    def clone(self):
        return self.copy()

    def to(self, dtype):
        return self if dtype == self.dtype else self.copy(dtype)

    def requires_grad_(self, enabled=True):
        self.requires_grad = enabled
        return self

    def __mul__(self, scalar):
        return Tensor(self.shape, ("scaled", self.signature, scalar), self.dtype)

    def split(self, size, dim=0):
        assert size == 1
        shape = list(self.shape); shape[dim] = 1
        return [Tensor(shape, ("token", self.signature, index), self.dtype)
                for index in range(self.shape[dim])]


class Runtime:
    """Metadata-only adapter: numerical results are supplied by metric scenarios."""
    def __init__(self, scenario):
        self.scenario = scenario
        self.calls, self.grad_calls, self.metrics, self.reports = [], [], [], []
        self.tune_calls, self.sessions = [], []
        self.active_sessions = 0
        self.tune_error = False
        self.events = self.peak_resets = self.counter = 0
        self.float64_live_at_timing = []
        self.torch = types.ModuleType("torch")
        self.torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
        self.torch.__version__ = "HOST_TEST_ADAPTER_NOT_TORCH"
        self.torch.version = types.SimpleNamespace(cuda="NOT_CUDA")
        self.torch.float32, self.torch.float64, self.torch.bfloat16 = "float32", "float64", "bfloat16"
        self.torch.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),
                                                   cudnn=types.SimpleNamespace())
        self.torch.set_float32_matmul_precision = lambda _: None
        self.torch.set_grad_enabled = lambda _: nullcontext()
        self.torch.no_grad = lambda: nullcontext()
        self.torch.device = lambda value: value
        self.torch.Generator = lambda **_: types.SimpleNamespace(manual_seed=lambda seed: seed)
        self.torch.randn, self.torch.zeros = self.randn, self.zeros
        self.torch.cat, self.torch.stack = self.cat, self.stack
        self.torch.autograd = types.SimpleNamespace(grad=self.grad)
        self.torch.cuda = types.SimpleNamespace(is_available=lambda: True, set_device=lambda _: None,
            get_device_name=lambda: "HOST_CONTROL_FLOW_ADAPTER", get_device_capability=lambda: (0,0),
            synchronize=lambda: None, memory_allocated=lambda: 0, max_memory_allocated=lambda: 0,
            reset_peak_memory_stats=self.reset_peak, Event=self.event)
        self.module = types.ModuleType("shared_gdn_cuda.torch.module")
        self.module.native_forward = self.native
        self.module.make_flat_parameters = lambda cfg, **kw: Tensor((8,), ("parameters",kw["seed"]), kw["dtype"])
        self.module.cache_shape = lambda cfg, batch_size=None: (cfg.loops, 2) if batch_size is None else (cfg.loops, batch_size, 2)
        self.extension = types.SimpleNamespace(binding_api_version=lambda: -1,
                                               __file__="HOST_TEST_ADAPTER_NOT_NATIVE")
        self.module.load_extension = lambda: self.extension
        self.module.WeightCacheSession = self.session
        self.fla_reference = types.ModuleType("shared_gdn_cuda.torch.fla_reference")
        self.fla_reference.fla_loop, self.fla_reference.fla_metadata = self.fla, lambda **kwargs: {"host_adapter": True, **kwargs}
        self.fla_package = types.ModuleType("fla")
        self.fla_package.__spec__ = importlib.machinery.ModuleSpec("fla", loader=None)
        self.autotune_module = types.ModuleType("shared_gdn_cuda.torch.autotune")
        self.autotune_module.autotune = self.autotune

    def randn(self, shape, **kwargs):
        assert kwargs.get("dtype") in ("float32","bfloat16"), "fixtures must explicitly originate in storage dtype"
        self.counter += 1
        return Tensor(shape, ("random", self.counter, kwargs.get("generator")), kwargs.get("dtype","float32"))

    def zeros(self, shape, **kwargs):
        assert kwargs.get("dtype") == "float32", "initial cache must explicitly originate in FP32"
        return Tensor(shape, ("zeros", tuple(shape)), kwargs.get("dtype","float32"))

    @staticmethod
    def cat(values, dim=0):
        shape = list(values[0].shape); shape[dim] = sum(t.shape[dim] for t in values)
        return Tensor(shape, ("cat",tuple(t.signature for t in values)),
                      values[0].dtype, values[0].owner, True)

    @staticmethod
    def stack(values, dim=0):
        shape = list(values[0].shape); shape.insert(dim,len(values))
        return Tensor(shape, ("stack",tuple(t.signature for t in values)),
                      values[0].dtype, values[0].owner, any(t.decoded for t in values))

    def session(self, params, **options):
        self.sessions.append(options.copy())
        assert not {"chunk_size", "window_size", "state_stride", "batch_tile"} & options.keys(), "schedule keys must not reach WeightCacheSession"
        return Session(options, self)

    def autotune(self, x, params, cfg, initial, **kwargs):
        assert not self.active_sessions, "tuning must not overlap an existing weight-cache session"
        self.tune_calls.append(dict(shape=x.shape, x=x.signature, p=params.signature,
                                    initial=initial.signature, initial_owner=initial.owner,
                                    dtype=x.dtype, initial_dtype=initial.dtype,
                                    metrics_before=len(self.metrics), events_before=self.events,
                                    calls_before=len(self.calls), **kwargs))
        if self.tune_error:
            error = RuntimeError("no candidate met fixed accuracy budgets")
            error.report = {"status": "no_valid_candidate", "host_adapter": True}
            raise error
        selected = dict(kwargs["base_options"])
        selected.update(recurrence="wy", wy_precision="bf16x6", wy_chunk_size=64,
                        wy_value_tile=8, wy_tensor_warps=4, param_grad_rows=128,
                        chunk_size=32, window_size=512, batch_tile=2, state_stride=3)
        if kwargs["phase"] == "decode":
            selected.update(recurrence="recurrent", wy_precision="fp32", wy_tensor_warps=1,
                            window_size=1, wy_value_tile=0)
        return types.SimpleNamespace(options=selected, report={"host_adapter": True, "selected_options": selected,
                                                               "tuning_wall_ms": 10., "cache_hit": False})

    def operation(self, owner, x, p, cfg, initial, options):
        assert x.dtype == p.dtype
        assert initial.dtype == ("float32" if x.dtype=="bfloat16" else x.dtype)
        if x.shape[-2] == 1:
            assert initial.owner == owner, ("decode must use its own prefill cache",owner,initial.owner)
        if owner == "oracle":
            assert options["recurrence"] == "recurrent" and options["allow_tf32"] is False
            assert options["wy_precision"] == "fp32" and options["parallel_param_grads"] is False
        self.calls.append(dict(owner=owner, dtype=x.dtype, tokens=x.shape[-2], batch=x.shape[0] if x.ndim == 3 else 1, x=x.signature,
                               p=p.signature, initial=initial.signature, initial_dtype=initial.dtype, initial_owner=initial.owner,
                               options=options.copy()))
        signature = (owner, x.signature, initial.signature)
        return Tensor(x.shape, ("output",signature), x.dtype, owner), Tensor(initial.shape, ("state",signature), initial.dtype, owner)

    def native(self, x, p, cfg, *, initial, **options):
        options = options.copy()
        session = options.pop("session",None)
        if session is not None:
            assert all(options[key] == value for key, value in session.options.items()), "session/dispatch options diverged"
        return self.operation("oracle" if p.dtype=="float64" else "native", x,p,cfg,initial,options)

    def fla(self,x,p,cfg,*,initial,**options):
        return self.operation("fla",x,p,cfg,initial,options)

    def grad(self, outputs, leaves, seeds):
        owner = outputs[0].owner
        assert all(t.dtype == o.dtype for t,o in zip(seeds,outputs))
        self.grad_calls.append(dict(owner=owner,dtype=outputs[0].dtype,seeds=tuple(t.signature for t in seeds),
                                    seed_ids=tuple(id(t) for t in seeds)))
        return tuple(Tensor(t.shape,("grad",index,t.signature),t.dtype,owner) for index,t in enumerate(leaves))

    def reset_peak(self):
        self.peak_resets += 1
        gc.collect()
        self.float64_live_at_timing.append(sum(t.dtype=="float64" for t in Tensor.live))
        assert self.float64_live_at_timing[-1]==0, "FP64 oracle tensors retained in timed memory peaks"

    def event(self, **kwargs):
        self.events += 1
        return types.SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 1.)

    def metric(self, torch, actual, reference, atol, rtol, **kwargs):
        label=kwargs.get("label","")
        self.metrics.append(dict(label=label,actual=actual.owner,reference=reference.owner,
                                 actual_dtype=actual.dtype,reference_dtype=reference.dtype,atol=atol,rtol=rtol))
        valid, passed = True, True
        peer = actual.owner=="native" and reference.owner=="fla"
        native_oracle = actual.owner=="native" and reference.owner=="oracle"
        baseline_oracle = actual.owner=="fla" and reference.owner=="oracle"
        if self.scenario=="peer_output" and peer and label.endswith("outputs") and not actual.decoded: passed=False
        if self.scenario=="peer_gradient" and peer and label.endswith("dparams"): passed=False
        if self.scenario=="peer_decode" and peer and actual.decoded: passed=False
        if self.scenario=="native_bad" and native_oracle and label.endswith("dinitial"): passed=False
        if self.scenario=="policy_ok_strict_bad" and (native_oracle or baseline_oracle): passed=False
        if self.scenario=="baseline_bad" and baseline_oracle: passed=False
        if self.scenario=="invalid_native" and native_oracle: valid=passed=False
        if self.scenario=="invalid_fla" and (baseline_oracle or peer): valid=passed=False
        return dict(valid=valid,passed=passed,atol=atol,rtol=rtol,
                    elements_outside_tolerance=int(not passed),max_scaled_error=0. if passed else 1.25,
                    label=label,host_adapter=True)

    def policy_metrics(self,torch,actual,baseline,oracle,budgets,**kwargs):
        # Arithmetic is exercised independently in check_accuracy_metrics.py;
        # these markers test the real benchmark decision and lifetime flow.
        assert actual.keys()==baseline.keys()==oracle.keys()
        assert all(v.owner=='oracle' for v in oracle.values())
        assert all(v.owner=='fla' for v in baseline.values())
        assert kwargs['parameter_slices']==[('all',0,8)]
        passed=self.scenario!='policy_bad'
        return {key:dict(valid=True,passed=passed,policy='fla_comparable',host_adapter=True)
                for key in actual}

    def execute(self, extra=()):
        with tempfile.TemporaryDirectory(prefix="gdn-benchmark-host-") as tmp:
            path=Path(tmp)/"synthetic.json"
            args=["--lengths","2048","--dim","4","--heads","1","--key-dim","2","--value-dim","2",
                  "--loops","2","--variants","native_window_wy","--phases","prefill","backward","forward_backward","decode",
                  "--decode-steps","2","--warmup","0","--repeats","1","--report",str(path),*extra]
            modules={"torch":self.torch,"fla":self.fla_package,
                     "shared_gdn_cuda.torch.module":self.module,"shared_gdn_cuda.torch.fla_reference":self.fla_reference,
                     "shared_gdn_cuda.torch.autotune":self.autotune_module}
            with patch.dict(sys.modules,modules), patch.object(benchmark,"tensor_metrics",self.metric), \
                    patch.object(benchmark,"fla_comparable_results",self.policy_metrics), \
                    patch.object(benchmark,"parameter_gradient_slices",lambda cfg:[("all",0,8)]), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code=benchmark.main(args)
            return code,json.loads(path.read_text())


class Session:
    def __init__(self, options, runtime): self.options, self.runtime = options, runtime
    def __enter__(self):
        self.runtime.active_sessions += 1
        return self
    def __exit__(self,*_):
        self.runtime.active_sessions -= 1
        return False
    def stats(self): return {"host_adapter":True}


class BenchmarkAccuracyTest(unittest.TestCase):
    def test_autotuned_overlap_is_one_calibration_with_only_flag_changed(self):
        runtime=Runtime("ok")
        code,report=runtime.execute(["--variants","native_window_autotuned","native_window_autotuned_overlap",
                                     "--autotune-fixed-window"])
        self.assertEqual(code,0,report)
        self.assertEqual(len(runtime.tune_calls),1)
        self.assertFalse(runtime.tune_calls[0]['tune_overlap'])
        self.assertTrue(runtime.tune_calls[0]['fixed_window'])
        for phase in ('prefill','backward','forward_backward','decode'):
            pair=[r for r in report['results'] if r['phase']==phase and r['variant']!='fla']
            a,b=pair
            self.assertFalse(a['native_options']['overlap']); self.assertTrue(b['native_options']['overlap'])
            self.assertEqual(benchmark._plan_differences(a,b,('overlap',)),{})
        self.assertEqual(len(report['native_ablations']),4)
        self.assertTrue(all(r['status']=='matched_configuration' for r in report['native_ablations']))

    def test_overlap_variant_alone_still_calibrates_and_decode_has_prompt_plan(self):
        runtime=Runtime("ok")
        code,report=runtime.execute(["--variants","native_window_autotuned_overlap","--phases","decode"])
        self.assertEqual(code,0,report)
        self.assertEqual(len(runtime.tune_calls),1)
        row=next(r for r in report['results'] if r['variant']!='fla')
        self.assertEqual(row['native_schedule']['window_size'],1)
        self.assertEqual(row['native_prompt_schedule']['window_size'],2048)
        self.assertTrue(row['native_options']['overlap'])

    def test_cache_siblings_do_not_toggle_overlap_or_retune(self):
        runtime=Runtime("ok")
        code,report=runtime.execute(["--variants","native_window_autotuned","native_window_autotuned_policy",
                                     "native_window_autotuned_prewarm","--phases","prefill"])
        self.assertEqual(code,0,report); self.assertEqual(len(runtime.tune_calls),1)
        rows={r['variant']:r for r in report['results']}
        a=rows['native_window_autotuned']
        for suffix,flag in (('policy','cache_weights'),('prewarm','prewarm_weights')):
            b=rows['native_window_autotuned_'+suffix]
            self.assertEqual(benchmark._plan_differences(a,b,(flag,)),{})
            self.assertTrue(b['native_options'][flag]); self.assertFalse(b['native_options']['overlap'])

    def test_diagnostic_timing_retains_failure_and_disqualifies_speedup(self):
        runtime=Runtime(scenario='native_bad')
        code,report=runtime.execute(['--diagnostic-timing'])
        self.assertEqual(code,1,report)
        self.assertEqual(report['status'],'diagnostic_accuracy_failed')
        rows=[r for r in report['results'] if r['variant']!='fla']
        self.assertTrue(rows)
        self.assertTrue(all(r['timing_classification']=='diagnostic_accuracy_failed' for r in rows))
        self.assertTrue(all(r['speedup_vs_fla'] is None for r in rows))
        runtime=Runtime(scenario='invalid_native')
        code,report=runtime.execute(['--diagnostic-timing'])
        self.assertEqual(code,1,report)
        self.assertFalse(any(r['variant']!='fla' for r in report['results']))
        self.assertTrue(report['skipped_nonfinite'])

    def test_diagnostic_policy_failure_is_not_qualified_by_strict_pass(self):
        runtime=Runtime(scenario='policy_bad')
        code,report=runtime.execute(['--accuracy-policy','fla_comparable','--diagnostic-timing'])
        self.assertEqual(code,1,report)
        self.assertTrue(all(r['speedup_vs_fla'] is None and r['policy_speedup_vs_fla'] is None
                            for r in report['results'] if r['variant']!='fla'))

    def test_distribution_policy_keeps_separate_verdict_and_strict_failures(self):
        runtime=Runtime("native_bad")
        code,report=runtime.execute(['--accuracy-policy','fla_distribution'])
        self.assertEqual(code,0,report)
        self.assertEqual(report['status'],'fla_distribution_passed')
        for row in report['results']:
            if row['variant']=='fla': continue
            self.assertFalse(row['native_accuracy_passed'])
            self.assertTrue(row['policy_accuracy_passed'])
            self.assertEqual(row['timing_classification'],'fla_distribution_qualified')
            self.assertIsNone(row['speedup_vs_fla'])
            self.assertIsNotNone(row['policy_speedup_vs_fla'])
        self.assertIn('fla_distribution',report['accuracy_preflight'][-1])
        self.assertNotIn('fla_comparable',report['accuracy_preflight'][-1])

    def test_distribution_pairs_and_scaling_keep_strict_separate(self):
        runtime=Runtime('native_bad')
        code,report=runtime.execute(['--accuracy-policy','fla_distribution','--batch-sizes','1','8',
            '--variants','native_window_fixed_bf16','native_window_fixed_bf16_overlap','--phases','forward_backward'])
        self.assertEqual(code,0,report)
        for row in report['native_ablations']:
            self.assertFalse(row['speedup_accuracy_qualified']);self.assertIsNone(row['speedup_vs_control'])
            self.assertTrue(row['policy_speedup_qualified']);self.assertIsNotNone(row['policy_speedup_vs_control'])
        for row in report['batch_scaling']:
            if row['variant']=='fla': continue
            self.assertFalse(row['accuracy_qualified']);self.assertTrue(row['policy_accuracy_qualified'])
            self.assertIsNotNone(row['policy_throughput_ratio'])
        native=next(r for r in report['results'] if r['variant']=='native_window_fixed_bf16_overlap' and r['batch_size']==8)
        native['native_options']['wy_value_tile']=8
        benchmark.update_comparisons(report)
        pair=next(r for r in report['native_ablations'] if r['batch_size']==8)
        self.assertFalse(pair['policy_speedup_qualified']);self.assertIsNone(pair['policy_speedup_vs_control'])
        native['accuracy_policy']='fla_comparable'
        benchmark.update_comparisons(report)
        scale=next(r for r in report['batch_scaling'] if r['variant']=='native_window_fixed_bf16_overlap')
        self.assertFalse(scale['policy_accuracy_qualified'])

    def test_distribution_failure_is_diagnostic_only(self):
        runtime=Runtime("policy_bad")
        code,report=runtime.execute(['--accuracy-policy','fla_distribution','--diagnostic-timing'])
        self.assertEqual(code,1,report)
        self.assertEqual(report['status'],'diagnostic_accuracy_failed')
        self.assertTrue(all(r['policy_speedup_vs_fla'] is None for r in report['results']))

    def test_fixed_controls_never_autotune_and_only_named_flag_changes(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(['--variants','native_window_fixed_bf16','native_window_fixed_bf16_overlap',
                                     'native_window_fixed_bf16_warp4','--phases','prefill','forward_backward'])
        self.assertEqual(code,0,report);self.assertEqual(runtime.tune_calls,[])
        self.assertEqual(len(report['native_ablations']),4)
        for row in report['native_ablations']:
            self.assertEqual(row['status'],'matched_configuration')
            self.assertEqual(row['other_setting_differences'],{})
            self.assertIn(row['changed_option'],('overlap','wy_tensor_warps'))

    def test_explicit_tuning_objective_and_finalist_settings(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(['--variants','native_window_autotuned','--phases','prefill','forward_backward',
            '--autotune-objective','prefill','--autotune-finalists','3','--autotune-finalist-rounds','6',
            '--autotune-finalist-repeats','9','--autotune-min-improvement','.04'])
        self.assertEqual(code,0,report)
        self.assertEqual(report['autotune_selection_objective'],'prefill')
        args=runtime.tune_calls[0]
        self.assertEqual(args['phase'],'prefill');self.assertIsNone(args['cotangents'])
        self.assertEqual((args['finalist_count'],args['finalist_rounds'],args['finalist_repeats']),(3,6,9))
        self.assertEqual(args['min_improvement'],.04)
        self.assertEqual((args['warmup'],args['repeats']),(3,7))

    def test_invalid_stability_settings_rejected(self):
        for options in (['--autotune-finalists','1'],['--autotune-finalist-rounds','1'],
                        ['--autotune-finalist-repeats','101'],['--autotune-min-improvement','nan'],
                        ['--autotune-objective','training','--phases','prefill'],
                        ['--autotune-objective','decode','--phases','prefill']):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                benchmark.parse_args(options)

    def test_cli_defaults_and_independent_budgets(self):
        args=benchmark.parse_args([])
        self.assertEqual(args.accuracy_gate,"fp64")
        for fp64 in (False,True):
            self.assertEqual(benchmark.tolerances(args,False,fp64),(5e-4,3e-3))
            self.assertEqual(benchmark.tolerances(args,True,fp64),(2e-3,5e-3))
        custom=benchmark.parse_args(["--atol","0.1","--rtol","0.2","--grad-atol","0.3","--grad-rtol","0.4"])
        self.assertEqual(benchmark.tolerances(custom),(0.1,0.2))
        self.assertEqual(benchmark.tolerances(custom,True),(0.3,0.4))
        self.assertEqual(benchmark.tolerances(custom,False,True),(5e-4,3e-3))
        self.assertEqual(benchmark.tolerances(custom,True,True),(2e-3,5e-3))

    def test_tuning_knob_defaults_and_rejected_invalid_values(self):
        args = benchmark.parse_args([])
        self.assertEqual((args.wy_value_tile, args.wy_tensor_warps, args.param_grad_rows), (0, 1, 256))
        self.assertNotIn("native_window_autotuned", args.variants)
        self.assertIsNone(args.autotune_budget_mib)
        self.assertIsNone(args.autotune_cache)
        for argv in (["--wy-value-tile", "3"], ["--wy-tensor-warps", "3"], ["--param-grad-rows", "64"],
                     ["--autotune-budget-mib", "nan"], ["--autotune-budget-mib", "inf"],
                     ["--autotune-budget-mib", "0"], ["--autotune-budget-mib", "1e-10"],
                     ["--autotune-max-candidates", "1"], ["--autotune-warmup", "-1"],
                     ["--autotune-repeats", "0"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark.parse_args(argv)

    def test_manual_tiles_reach_session_forward_report_and_keep_oracle_defaults(self):
        runtime = Runtime("pass")
        code, report = runtime.execute(["--wy-value-tile", "16", "--wy-tensor-warps", "2", "--param-grad-rows", "512"])
        self.assertEqual(code, 0, report)
        for call in runtime.calls:
            if call["owner"] == "fla": continue
            opts = call["options"]
            expected = (0, 1, 256) if call["owner"] == "oracle" else (16, 2, 512)
            self.assertEqual(tuple(opts[key] for key in ("wy_value_tile", "wy_tensor_warps", "param_grad_rows")), expected)
        for row in report["results"]:
            if row["variant"] == "fla": continue
            self.assertEqual(row["native_execution"]["wy_value_tile_requested"], 16)
            self.assertEqual(row["native_execution"]["wy_tensor_warps_requested"], 2)
            self.assertEqual(row["native_execution"]["param_grad_rows_requested"], 512)
        self.assertFalse(runtime.tune_calls)

    def test_autotuned_training_one_fixed_plan_per_workload_before_accuracy(self):
        runtime = Runtime("pass")
        code, report = runtime.execute(["--variants", "native_window_autotuned", "native_window_wy",
                                      "--batch-sizes", "1", "8", "--lengths", "2048", "8192",
                                      "--autotune-budget-mib", "128", "--autotune-max-candidates", "7",
                                      "--autotune-warmup", "2", "--autotune-repeats", "4",
                                      "--autotune-cache", "/tmp/host-only-cache-not-written.json"])
        self.assertEqual(code, 0, report)
        self.assertEqual(len(runtime.tune_calls), 4)
        self.assertEqual(len(report["autotuning"]), 4)
        for call, tuning in zip(runtime.tune_calls, report["autotuning"]):
            self.assertEqual(call["phase"], "training")
            self.assertEqual((call["budget_bytes"], call["max_candidates"], call["warmup"], call["repeats"]), (128*2**20, 7, 2, 4))
            self.assertEqual(call["base_options"]["matmul_precision"], "auto")
            self.assertTrue(call["allow_tensor_core"])
            self.assertTrue(tuning["fixed_plan_reused_across_phases"])
            self.assertEqual(tuning["reused_for_phases"], ["prefill", "backward", "forward_backward", "decode"])
            self.assertGreaterEqual(tuning["startup_wall_ms"], 0)
            later = runtime.calls[call["calls_before"]:]
            native = next(c for c in later if c["owner"] == "native" and c["tokens"] > 1)
            self.assertEqual((call["x"], call["p"]), (native["x"], native["p"]))
        self.assertEqual(runtime.tune_calls[0]["metrics_before"], 0)
        self.assertEqual(runtime.tune_calls[0]["events_before"], 0)
        for row in report["results"]:
            if row["variant"] == "native_window_autotuned":
                self.assertEqual(row["autotuning_objective"], "training")
                self.assertEqual(row["native_options"]["wy_tensor_warps"], 4)
                self.assertEqual(row["wy_chunk_size"], 64)
                self.assertEqual(row["native_schedule"]["state_stride"], 3)
                self.assertEqual(row["batch_tile"], 2)
                self.assertEqual(row["effective_window"], 1 if row["phase"] == "decode" else 512)
            elif row["variant"] == "native_window_wy":
                self.assertEqual(row["native_options"]["wy_tensor_warps"], 1)
                self.assertEqual(row["native_schedule"]["state_stride"], 2)
                self.assertEqual(row["batch_tile"], 0)
        preflight = [r for r in report["accuracy_preflight"] if r["variant"] == "native_window_autotuned"]
        self.assertEqual(len(preflight), 4)
        self.assertTrue(all(r["native_options"]["wy_tensor_warps"] == 4 for r in preflight))
        self.assertTrue(all(r["native_schedule"]["window_size"] == 512 for r in preflight))

    def test_autotuned_prefill_keeps_projection_policy_and_budget(self):
        runtime = Runtime("pass")
        code, report = runtime.execute(["--variants", "native_window_autotuned", "--phases", "prefill",
                                      "--dtype", "bfloat16", "--matmul-precision", "fp32", "--no-autotune-tensor-core"])
        self.assertEqual(code, 0, report)
        call = runtime.tune_calls[0]
        self.assertEqual(call["phase"], "prefill")
        self.assertIsNone(call["cotangents"])
        self.assertFalse(call["allow_tensor_core"])
        self.assertEqual(call["base_options"]["matmul_precision"], "fp32")
        self.assertEqual((call["dtype"], call["initial_dtype"]), ("bfloat16", "float32"))
        self.assertIsNone(call["budget_bytes"])
        self.assertFalse(runtime.grad_calls)
        self.assertEqual(report["accuracy_contract"]["budgets"]["vs_fp64"]["gradient"], {"atol": .03, "rtol": .1})

    def test_autotuned_decode_prefills_once_for_calibration_then_uses_finite_prompt_window(self):
        runtime = Runtime("pass")
        code, report = runtime.execute(["--variants", "native_window_autotuned", "--phases", "decode",
                                      "--batch-sizes", "8", "--dtype", "bfloat16", "--window-size", "1024"])
        self.assertEqual(code, 0, report)
        self.assertEqual(len(runtime.tune_calls), 1)
        call = runtime.tune_calls[0]
        self.assertEqual((call["phase"], call["shape"], call["initial_owner"]), ("decode", (8, 1, 4), "native"))
        self.assertEqual(call["base_options"]["window_size"], 1)
        self.assertIsNone(call["cotangents"])
        self.assertEqual((call["metrics_before"], call["events_before"], call["calls_before"]), (0, 0, 1))
        native = [c for c in runtime.calls[1:] if c["owner"] == "native"]
        self.assertTrue(native)
        for item in native:
            self.assertEqual(item["options"]["recurrence"], "recurrent")
            self.assertEqual(item["options"]["window_size"], 1 if item["tokens"] == 1 else 1024)
        tune = report["autotuning"][0]
        self.assertEqual((tune["calibration_tokens"], tune["prompt_prefill_window"]), (1, 1024))
        self.assertEqual(report["results"][-1]["effective_window"], 1)
        self.assertEqual(runtime.active_sessions, 0)

    def test_training_tuner_uses_same_cotangents_as_preflight_and_timed_backward(self):
        for dtype in ("float32", "bfloat16"):
            for batch in (1,8):
                runtime=Runtime("pass")
                code,report=runtime.execute(["--variants","native_window_autotuned", "--dtype",dtype,
                    "--batch-sizes",str(batch), "--phases","backward","forward_backward"])
                self.assertEqual(code,0,report)
                call=runtime.tune_calls[0]
                dy,ds=call["cotangents"]
                self.assertEqual((dy.dtype,ds.dtype),(dtype,"float32"))
                self.assertEqual((dy.signature[0],dy.signature[-1]),("scaled",.1))
                self.assertEqual((ds.signature[0],ds.signature[-1]),("scaled",.05))
                expected_ids=(id(dy),id(ds))
                expected_values=(dy.signature,ds.signature)
                native_and_fla=[g for g in runtime.grad_calls if g["owner"]!="oracle"]
                self.assertGreaterEqual(len(native_and_fla),6)  # preflight plus steady/setup calls
                self.assertTrue(all(g["seed_ids"]==expected_ids for g in native_and_fla))
                self.assertTrue(all(g["seeds"]==expected_values for g in runtime.grad_calls))
                self.assertEqual(report["autotuning"][0]["cotangent_policy"],"benchmark_same_dy_ds")
                self.assertEqual(report["accuracy_contract"]["budgets"]["vs_fp64"]["gradient"],
                                 {"atol":.03,"rtol":.1} if dtype=="bfloat16" else {"atol":2e-3,"rtol":5e-3})

    def test_autotuned_failure_preserves_calibration_report_and_accuracy_gate(self):
        runtime = Runtime("pass")
        runtime.tune_error = True
        code, report = runtime.execute(["--variants", "native_window_autotuned"])
        self.assertEqual(code, 1)
        self.assertEqual(report["autotuning"][0]["calibration"]["status"], "no_valid_candidate")
        self.assertEqual(report["autotuning"][0]["status"], "failed")
        self.assertFalse(report["results"])
        self.assertFalse(runtime.metrics)
        self.assertEqual(runtime.events, 0)
        runtime = Runtime("native_bad")
        code, report = runtime.execute(["--variants", "native_window_autotuned"])
        self.assertEqual(code, 1, report)
        self.assertEqual(len(runtime.tune_calls), 1)
        self.assertFalse(report["results"])
        self.assertEqual(runtime.events, 0)
        self.assertFalse(report["accuracy_preflight"][-1]["native_accuracy_passed"])

    def test_report_records_loaded_binding_identity(self):
        # Deliberately not the current ABI: this stub bypasses the real loader
        # guard and verifies the report reads the loaded object, not a constant.
        runtime = Runtime("pass")
        code, report = runtime.execute(["--phases", "prefill"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["environment"]["native_binding_api_version"], -1)
        self.assertEqual(report["environment"]["native_extension_file"], "HOST_TEST_ADAPTER_NOT_NATIVE")
        del runtime.extension.__file__
        code, report = runtime.execute(["--phases", "prefill"])
        self.assertEqual(code, 0, report)
        self.assertIsNone(report["environment"]["native_extension_file"])

    def test_execution_metadata_resolves_precision_without_claiming_tensor_cores(self):
        for dtype, requested, allow_tf32, expected in (
            ("float32", "auto", False, "fp32"),
            ("float32", "auto", True, "tf32"),
            ("bfloat16", "auto", False, "bf16"),
            ("bfloat16", "fp32", False, "fp32"),
            ("bfloat16", "tf32", False, "tf32"),
            ("float32", "bf16", False, "bf16"),
        ):
            with self.subTest(dtype=dtype, requested=requested, allow_tf32=allow_tf32):
                options = dict(gemm="cublas", matmul_precision=requested, allow_tf32=allow_tf32, recurrence="auto")
                data = benchmark.native_execution_metadata(dtype, options, {"cublas_phase_calls": 7})
                self.assertEqual(data["projection_precision_requested"], requested)
                self.assertEqual(data["projection_precision_effective"], expected)
                self.assertEqual(data["projection_backend"], "cublas")
                self.assertTrue(data["cublas_observed_session"])
                self.assertEqual(data["tensor_core_usage"], "not_profiled")
                self.assertEqual(data["wy_core_when_selected"], "strict_fp32_simt")

    def test_execution_observations_do_not_infer_dispatch_from_requested_mode(self):
        options = dict(gemm="cublas", recurrence="auto")
        # One session can contain WY prompt prefill and recurrent decode. These
        # are session observations, not a claim that the timed decode used WY.
        stats = dict(wy_forward_calls=4, wy_backward_calls=0, parallel_forward_launches=8,
                     parallel_backward_launches=0, recurrence_fallbacks=1, cublas_phase_calls=20)
        data = benchmark.native_execution_metadata("float32", options, stats)
        self.assertEqual(data["recurrence_requested"], "auto")
        self.assertEqual(data["recurrence_observed_session"], ["wy", "parallel_recurrent", "scalar_recurrent_fallback"])
        for absent in (None, {}, {"wy_forward_calls": 0, "wy_backward_calls": 0}):
            data = benchmark.native_execution_metadata("float32", {"recurrence": "wy"}, absent)
            self.assertEqual(data["recurrence_requested"], "wy")
            self.assertEqual(data["recurrence_observed_session"], [])
            self.assertIsNone(data["cublas_observed_session"])
        data = benchmark.native_execution_metadata("bfloat16", {"gemm": "scalar", "recurrence": "recurrent"}, {"cublas_phase_calls": 0})
        self.assertEqual(data["projection_backend"], "scalar")
        self.assertEqual(data["projection_precision_effective"], "bf16")
        self.assertFalse(data["cublas_observed_session"])
        self.assertEqual(data["recurrence_observed_session"], [])

    def test_wy_and_gradient_reduction_ablation_options_do_not_change_accuracy_budgets(self):
        variants = ("native_window_wy_reference", "native_window_wy_parallel",
                    "native_window_wy_tensor", "native_window_wy_optimized")
        expected = (("fp32", False), ("fp32", True), ("bf16x6", False), ("bf16x6", True))
        for dtype in ("float32", "bfloat16"):
            runtime = Runtime("pass")
            code, report = runtime.execute(["--dtype", dtype, "--variants", *variants,
                                           "--wy-precision", "bf16x6", "--no-parallel-param-grads"])
            self.assertEqual(code, 0, report)
            by_name = {row["variant"]: row for row in report["results"]}
            for name, (precision, parallel) in zip(variants, expected):
                options = by_name[name]["native_options"]
                self.assertEqual((options["wy_precision"], options["parallel_param_grads"]), (precision, parallel))
                metadata = by_name[name]["native_execution"]
                self.assertEqual(metadata["wy_precision_requested"], precision)
                self.assertEqual(metadata["parallel_param_grads_requested"], parallel)
                self.assertIn("bf16x6_wmma" if precision == "bf16x6" else "strict_fp32", metadata["wy_core_when_selected"])
            reference = benchmark.parse_args(["--dtype", dtype])
            for group, oracle in (("vs_fla", False), ("vs_fp64", True)):
                for kind, gradient in (("forward", False), ("gradient", True)):
                    atol, rtol = benchmark.tolerances(reference, gradient, oracle)
                    self.assertEqual(report["accuracy_contract"]["budgets"][group][kind], {"atol": atol, "rtol": rtol})
        failed = Runtime("native_bad")
        code, report = failed.execute(["--variants", "native_window_wy_optimized"])
        self.assertEqual(code, 1, report)
        self.assertFalse(report["results"], "Tensor Core variant must not bypass the accuracy gate")

    def test_optimization_dispatch_counters_are_distinct_from_hardware_metrics(self):
        data = benchmark.native_execution_metadata("bfloat16",
            {"wy_precision": "bf16x6", "parallel_param_grads": True},
            {"wy_tensor_forward_calls": 4, "wy_tensor_backward_calls": 1, "param_reduction_calls": 2})
        self.assertTrue(data["wy_tensor_dispatch_observed_session"])
        self.assertTrue(data["param_reduction_observed_session"])
        self.assertEqual(data["tensor_core_usage"], "not_profiled")

    def test_optimization_entry_points_do_not_install_missing_dependencies(self):
        from shared_gdn_cuda.torch import profile_cache, test_wy, test_mixed_precision
        for entry in (profile_cache, test_wy, test_mixed_precision):
            with tempfile.TemporaryDirectory(prefix="gdn-options-host-") as tmp:
                report = Path(tmp)/"unavailable.json"
                extra = (["--wy-value-tile", "16", "--wy-tensor-warps", "4", "--param-grad-rows", "128"]
                         if entry is profile_cache else ["--long-length", "0", "--backward-length", "0"])
                with patch.object(entry.importlib.util, "find_spec", return_value=None), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = entry.main(["--wy-precision", "bf16x6", "--no-parallel-param-grads",
                                       "--report", str(report), *extra])
                data = json.loads(report.read_text())
                self.assertEqual(code, 2, data)
                self.assertEqual(data["status"], "unavailable")
                self.assertEqual(data["arguments"]["wy_precision"], "bf16x6")
                self.assertFalse(data["arguments"]["parallel_param_grads"])
                if entry is profile_cache:
                    self.assertEqual(tuple(data["arguments"][k] for k in ("wy_value_tile", "wy_tensor_warps", "param_grad_rows")), (16, 4, 128))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            profile_cache.main(["--dtype", "float64", "--wy-precision", "bf16x6"])
        self.assertEqual(error.exception.code, 2)

    def test_independent_budgets_reach_every_metric_at_2048(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(["--atol","0.11","--rtol","0.12","--grad-atol","0.13","--grad-rtol","0.14",
                                     "--fp64-atol","0.21","--fp64-rtol","0.22","--fp64-grad-atol","0.23","--fp64-grad-rtol","0.24"])
        self.assertEqual(code,0,report)
        for row in runtime.metrics:
            gradient=row["label"].split()[-1] in ("dx","dparams","dinitial")
            expected=((0.23,0.24) if gradient else (0.21,0.22)) if row["reference_dtype"]=="float64" else ((0.13,0.14) if gradient else (0.11,0.12))
            self.assertEqual((row["atol"],row["rtol"]),expected)

    def test_invalid_tolerances_and_gates(self):
        for prefix in ("","fp64-"):
            for grad in ("","grad-"):
                for field in ("atol","rtol"):
                    for value in ("nan","inf","-inf","-1")+(("0",) if field=="atol" else ()):
                        with self.subTest(prefix=prefix,grad=grad,field=field,value=value), redirect_stderr(io.StringIO()):
                            with self.assertRaises(SystemExit) as raised:
                                benchmark.parse_args(["--"+prefix+grad+field+"="+value])
                            self.assertEqual(raised.exception.code,2)
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit): benchmark.parse_args(["--accuracy-gate","none"])

    def test_default_accepts_output_gradient_and_decode_peer_tails(self):
        for scenario in ("peer_output","peer_gradient","peer_decode"):
            with self.subTest(scenario=scenario):
                runtime=Runtime(scenario); code,report=runtime.execute()
                self.assertEqual(code,0,report)
                self.assertEqual(report["status"],"passed_with_fla_mismatch")
                self.assertTrue(report["native_accuracy_passed"])
                self.assertFalse(report["fla_agreement_passed"])
                self.assertEqual(len(report["results"]),8)
                native=report["accuracy_preflight"][1]
                self.assertEqual(set(native["vs_fp64"]),{"outputs","cache","dx","dparams","dinitial"})
                self.assertEqual(set(native["decode"]["vs_fp64"]),{"outputs","cache"})
                self.assertEqual(len(runtime.float64_live_at_timing),8)

    def test_both_gate_rejects_only_after_all_diagnostics(self):
        runtime=Runtime("peer_output"); code,report=runtime.execute(["--accuracy-gate","both"])
        self.assertEqual(code,1); self.assertEqual(runtime.events,0)
        self.assertEqual(report["results"],[])
        self.assertEqual(len(report["accuracy_preflight"]),2)
        self.assertEqual(set(report["accuracy_preflight"][1]["gradients"]),{"dx","dparams","dinitial"})
        self.assertIn("decode",report["accuracy_preflight"][1])

    def test_native_or_invalid_errors_always_block_timing(self):
        for scenario in ("native_bad","invalid_native","invalid_fla"):
            with self.subTest(scenario=scenario):
                runtime=Runtime(scenario); code,report=runtime.execute()
                self.assertEqual(code,1); self.assertEqual(runtime.events,0)
                self.assertEqual(report["results"],[])
                self.assertEqual(len(report["accuracy_preflight"]),2)

    def test_baseline_failure_has_no_qualified_speedup(self):
        runtime=Runtime("baseline_bad"); code,report=runtime.execute()
        self.assertEqual(code,0,report)
        self.assertFalse(report["baseline_accuracy_passed"])
        for row in report["results"]:
            self.assertIsNone(row["speedup_vs_fla"])
            self.assertFalse(row["speedup_accuracy_qualified"])
            self.assertGreater(row["raw_speed_ratio_vs_fla"],0)

    def test_batch_sweep_uses_real_batch_and_untimed_serial_oracle(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(["--batch-sizes","1","16","--batch-tile","5"])
        self.assertEqual(code,0,report)
        self.assertEqual({r['batch_size'] for r in report['accuracy_preflight']},{1,16})
        self.assertEqual(len(report['results']),16)
        batched=[r for r in runtime.calls if r['batch']==16]
        self.assertEqual({r['owner'] for r in batched},{'native','fla'})
        self.assertTrue(all(r['options']['batch_tile']==5 for r in batched if r['owner']=='native'))
        oracle=[r for r in runtime.calls if r['owner']=='oracle']
        self.assertTrue(all(r['batch']==1 for r in oracle))
        self.assertEqual(sum(r['tokens']==2048 for r in oracle),17)
        self.assertEqual(sum(r['tokens']==1 for r in oracle),34)
        for row in report['results']:
            expected=row['batch_size']*(2 if row['phase']=='decode' else 2048)
            self.assertEqual(row['total_tokens'],expected)
            self.assertAlmostEqual(row['tokens_per_second'],expected*1000/row['host_ms_median'])
            if row['phase']=='decode': self.assertEqual(row['decode_step_ms'],row['host_ms_median']/2)
        self.assertFalse(any(runtime.float64_live_at_timing))

    def test_serial_batch_control_and_invalid_batch_options(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(["--batch-size","3","--variants","native_batch_serial"])
        self.assertEqual(code,0,report)
        self.assertTrue(any(r['owner']=='fla' and r['batch']==3 for r in runtime.calls))
        self.assertTrue(all(r['batch']==1 for r in runtime.calls if r['owner']=='native'))
        self.assertTrue(all(r['options']['window_size']==2048 for r in runtime.calls if r['owner']=='native' and r['tokens']==2048))
        for option in (["--batch-sizes","0"],["--batch-sizes","-1"],["--batch-tile","-1"]):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as raised:
                benchmark.parse_args(option)
            self.assertEqual(raised.exception.code,2)

    def test_bf16_storage_fp32_cache_and_independent_budgets(self):
        for precision in ('auto','fp32','tf32','bf16'):
            runtime=Runtime('pass')
            code,report=runtime.execute(['--dtype','bfloat16','--matmul-precision',precision,'--batch-sizes','3'])
            self.assertEqual(code,0,report)
            native=[r for r in runtime.calls if r['owner']=='native']
            self.assertTrue(native)
            self.assertTrue(all(r['dtype']=='bfloat16' and r['initial_dtype']=='float32' for r in native))
            self.assertTrue(all(r['options']['matmul_precision']==precision for r in native))
            for row in report['results']:
                if row['variant'] == 'fla':
                    self.assertIsNone(row['native_execution'])
                    continue
                metadata = row['native_execution']
                self.assertEqual(metadata['projection_precision_effective'], 'bf16' if precision == 'auto' else precision)
                self.assertEqual(metadata['projection_precision_requested'], precision)
                self.assertEqual(metadata['recurrence_requested'], 'wy')
                # The host runtime adapter has no actual CUDA dispatch counters.
                self.assertEqual(metadata['recurrence_observed_session'], [])
                self.assertIsNone(metadata['cublas_observed_session'])
                self.assertEqual(metadata['tensor_core_usage'], 'not_profiled')
            self.assertTrue(all(r['dtype']=='float64' and r['initial_dtype']=='float64' and
                                r['options']['matmul_precision']=='fp32'
                                for r in runtime.calls if r['owner']=='oracle'))
            for m in runtime.metrics:
                gradient=m['label'].split()[-1] in ('dx','dparams','dinitial')
                self.assertEqual((m['atol'],m['rtol']),(.03,.1) if gradient else (.02,.05))
            self.assertFalse(any(runtime.float64_live_at_timing))
        for options in (['--dtype','bfloat16','--allow-tf32'],['--matmul-precision','bf16','--allow-tf32'],
                        ['--matmul-precision','tf32','--variants','native_scalar']):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit): benchmark.parse_args(options)
        args=benchmark.parse_args(['--dtype','bfloat16','--atol','.5','--bf16-atol','.01','--bf16-fp64-atol','.015'])
        self.assertEqual(benchmark.tolerances(args),(.01,.05))
        self.assertEqual(benchmark.tolerances(args,fp64=True),(.015,.05))

    def test_shell_switch_and_clean_ablation_controls(self):
        self.assertFalse(benchmark.parse_args([]).parallel_shell)
        runtime=Runtime("pass")
        code,report=runtime.execute(["--parallel-shell", "--variants", "native_window_wy",
            "native_window_wy_reference", "native_window_wy_parallel", "native_window_wy_tensor",
            "native_window_wy_optimized", "native_window_wy_shell", "--phases", "backward"])
        self.assertEqual(code,0,report)
        for row in report["results"]:
            if row["variant"]=="fla": continue
            expected=row["variant"] in ("native_window_wy", "native_window_wy_shell")
            self.assertEqual(row["native_options"]["parallel_shell"],expected)
            self.assertEqual(row["native_execution"]["parallel_shell_requested"],expected)
            self.assertIn("shell_requested=",row["configuration_label"])
            self.assertIn("dw_policy=",row["configuration_label"])
        self.assertTrue(all(not c["options"]["parallel_shell"] for c in runtime.calls if c["owner"]=="oracle"))
        self.assertEqual(len(report["native_ablations"]),5)
        self.assertTrue(all(r["status"]=="matched_configuration" for r in report["native_ablations"]))
        meta=benchmark.native_execution_metadata("float32", {"parallel_shell":True},
            {"parallel_shell_forward_launches":2,"parallel_shell_backward_launches":1})
        self.assertTrue(meta["parallel_shell_observed_session"])
        self.assertEqual(meta["tensor_core_usage"],"not_profiled")

    def test_comparisons_reject_confounders_and_retain_partial_diagnostics(self):
        def row(name,ms,**options):
            return dict(variant=name,dtype="bfloat16",batch_size=1,phase="backward",length=2048,
                host_ms_median=ms,baseline_accuracy_passed=False,native_accuracy_passed=True,
                native_options=dict(wy_precision="fp32",parallel_param_grads=False,parallel_shell=False,**options),
                native_schedule=dict(window_size=2048,batch_tile=0,state_stride=2),
                effective_window=2048,effective_batch_tile=1)
        fla=row("fla",15.);control=row("native_window_wy_reference",25.)
        candidate=row("native_window_wy_parallel",18.);candidate["native_options"]["parallel_param_grads"]=True
        report={"results":[fla,control,candidate]}
        benchmark.update_comparisons(report)
        self.assertAlmostEqual(candidate["raw_speed_ratio_vs_fla"],15/18)
        self.assertIsNone(candidate["speedup_vs_fla"])
        pair=report["native_ablations"][0]
        # Native-vs-native isolation remains valid even if FLA failed its oracle.
        self.assertAlmostEqual(pair["speedup_vs_control"],25/18)
        candidate["native_options"]["wy_value_tile"]=4
        benchmark.update_comparisons(report)
        pair=report["native_ablations"][0]
        self.assertEqual(pair["status"],"configuration_mismatch")
        self.assertIn("native_options.wy_value_tile",pair["other_setting_differences"])
        self.assertIsNone(pair["raw_speed_ratio_vs_control"])
        self.assertFalse(pair["speedup_accuracy_qualified"])
        # Rebuild ratios before a whole sweep completes; a later failure cannot
        # erase completed diagnostic results or turn them accuracy-qualified.
        report["status"]="failed"
        self.assertIsNotNone(candidate["raw_speed_ratio_vs_fla"])
        self.assertIsNone(candidate["speedup_vs_fla"])

    def test_batch_scaling_separates_latency_throughput_and_plan_changes(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(["--batch-sizes","1","8","--phases","backward"])
        self.assertEqual(code,0,report)
        self.assertEqual(len(report["batch_scaling"]),2)
        for scale in report["batch_scaling"]:
            self.assertAlmostEqual(scale["throughput_ratio"],8/scale["batch_latency_ratio"])
            self.assertTrue(scale["same_requested_plan"])
        native=next(r for r in report["results"] if r["variant"]!="fla" and r["batch_size"]==8)
        native["native_schedule"]["batch_tile"]=1
        benchmark.update_comparisons(report)
        scale=next(s for s in report["batch_scaling"] if s["variant"]!="fla")
        self.assertFalse(scale["same_requested_plan"])
        self.assertIn("native_schedule.batch_tile",scale["plan_differences"])

    def test_batch_scaling_keeps_failed_selected_gate_unqualified(self):
        runtime=Runtime("pass")
        code,report=runtime.execute(["--batch-sizes","1","8","--phases","backward"])
        self.assertEqual(code,0,report)
        for row in report["results"]:
            if row["batch_size"]==8:
                row["accuracy_passed"]=False
                row["timing_classification"]="diagnostic_accuracy_failed"
        benchmark.update_comparisons(report)
        self.assertTrue(report["batch_scaling"])
        self.assertTrue(all(not row["accuracy_qualified"] for row in report["batch_scaling"]))

    def test_new_core_variants_are_independent_ablations(self):
        base=benchmark.VARIANTS['native_window_wy_core_reference']
        for name,key in (('native_window_wy_grad_tensor','wy_tensor_backward'),
                         ('native_window_wy_boundary_tensor','wy_tensor_boundary'),
                         ('native_window_wy_solve','wy_parallel_solve')):
            opts=benchmark.VARIANTS[name]
            self.assertEqual({k for k in opts if opts[k]!=base[k]}, {key})
        for name in ('native_window_wy_core_reference','native_window_wy_grad_tensor',
                     'native_window_wy_boundary_tensor','native_window_wy_core_tensor'):
            self.assertEqual(benchmark.VARIANTS[name]['wy_core_precision'],'bf16x6')
        combined=benchmark.VARIANTS['native_window_wy_core_tensor']
        self.assertTrue(combined['wy_tensor_backward'] and combined['wy_tensor_boundary'])
        self.assertFalse(combined['wy_parallel_solve'])
    def test_new_core_flags_preserve_oracle_and_accuracy_budgets(self):
        runtime=Runtime('pass')
        names=['native_window_wy_core_reference','native_window_wy_grad_tensor',
               'native_window_wy_boundary_tensor','native_window_wy_core_tensor','native_window_wy_solve']
        code,report=runtime.execute(['--dtype','bfloat16','--wy-tensor-backward','--wy-tensor-boundary','--wy-parallel-solve','--variants']+names)
        self.assertEqual(code,0,report)
        for call in runtime.calls:
            if call['owner']=='oracle':
                self.assertFalse(any(call['options'][k] for k in ('wy_tensor_backward','wy_tensor_boundary','wy_parallel_solve')))
        self.assertEqual(benchmark.tolerances(benchmark.parse_args(['--dtype','bfloat16']),True,True),(.03,.1))
        for row in report['native_ablations']:
            if row['control'].startswith('native_window_wy_core') or row['candidate']=='native_window_wy_core_tensor':
                self.assertEqual(row['status'],'matched_configuration')
    def test_new_core_counters_do_not_claim_hardware_measurement(self):
        options=dict(wy_tensor_backward=True,wy_tensor_boundary=True,wy_parallel_solve=True)
        data=benchmark.native_execution_metadata('bfloat16',options,{})
        self.assertTrue(data['wy_tensor_backward_requested'] and data['wy_tensor_boundary_requested'])
        self.assertEqual(data['wy_tensor_boundary_value_tile'],16)
        self.assertFalse(data['wy_tensor_gradient_observed_session'] or data['wy_tensor_boundary_observed_session'] or data['wy_parallel_solve_observed_session'])
        data=benchmark.native_execution_metadata('bfloat16',options,dict(wy_tensor_gradient_calls=2,wy_tensor_boundary_backward_calls=1,wy_parallel_solve_calls=1))
        self.assertTrue(data['wy_tensor_gradient_observed_session'] and data['wy_tensor_boundary_observed_session'] and data['wy_parallel_solve_observed_session'])
        self.assertEqual(data['tensor_core_usage'],'not_profiled')

    def test_fla_policy_labels_pass_without_relabelling_strict_results(self):
        runtime=Runtime('policy_ok_strict_bad')
        code,report=runtime.execute(['--dtype','bfloat16','--accuracy-policy','fla_comparable'])
        self.assertEqual(code,0,report)
        self.assertEqual(report['status'],'fla_comparable_passed')
        self.assertFalse(report['native_accuracy_passed'])
        self.assertFalse(report['baseline_accuracy_passed'])
        self.assertTrue(report['policy_accuracy_passed'])
        native=report['accuracy_preflight'][1]
        self.assertTrue(native['timing_allowed'])
        self.assertFalse(native['strict_gate_passed'])
        self.assertIn('fla_comparable',native['decode'])
        for row in report['results']:
            self.assertIsNone(row['speedup_vs_fla'])
            if row['variant']!='fla':
                self.assertTrue(row['policy_speedup_qualified'])
                self.assertGreater(row['policy_speedup_vs_fla'],0)
                self.assertEqual(row['timing_classification'],'fla_comparable_qualified')
        self.assertFalse(any(runtime.float64_live_at_timing))

    def test_fla_policy_rejection_invalid_data_and_optional_agreement_gate(self):
        for scenario,extra in (('policy_bad',()),('invalid_fla',()),('invalid_native',()),
                               ('peer_gradient',('--accuracy-gate','both'))):
            runtime=Runtime(scenario)
            code,report=runtime.execute(['--accuracy-policy','fla_comparable',*extra])
            self.assertEqual(code,1,report)
            self.assertEqual(runtime.events,0)
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            benchmark.parse_args(['--accuracy-policy','loose'])

    def test_policy_and_fla_chunk_are_forwarded_to_autotune(self):
        runtime=Runtime('pass')
        code,report=runtime.execute(['--accuracy-policy','fla_comparable','--variants','native_window_autotuned',
                                     '--fla-chunk-size','32'])
        self.assertEqual(code,0,report)
        self.assertEqual(runtime.tune_calls[0]['accuracy_policy'],'fla_comparable')
        self.assertEqual(runtime.tune_calls[0]['fla_chunk_size'],32)
        self.assertEqual(runtime.tune_calls[0]['max_candidates'],56)

    def test_direct_dot_variants_expose_effective_arithmetic_independently(self):
        runtime=Runtime('pass')
        names=['native_window_wy_grad_bf16','native_window_wy_boundary_bf16',
               'native_window_wy_core_bf16','native_window_wy_local_bf16','native_window_wy_all_bf16']
        code,report=runtime.execute(['--dtype','bfloat16','--variants',*names,'--phases','backward'])
        self.assertEqual(code,0,report)
        for row in report['results']:
            if row['variant']=='fla': continue
            self.assertEqual(row['native_execution']['wy_core_precision_requested'],
                'bf16x6' if row['variant']=='native_window_wy_local_bf16' else 'bf16')
            self.assertEqual(row['native_execution']['tensor_core_usage'],'not_profiled')
        meta=benchmark.native_execution_metadata('bfloat16',dict(wy_precision='bf16',wy_core_precision='bf16'),
            dict(wy_direct_forward_calls=1,wy_direct_gradient_calls=1,wy_direct_boundary_backward_calls=1))
        self.assertTrue(meta['wy_direct_local_observed_session'])
        self.assertTrue(meta['wy_direct_gradient_observed_session'])
        self.assertTrue(meta['wy_direct_boundary_observed_session'])

    def test_fp64_same_values_and_cotangents_and_not_timed(self):
        runtime=Runtime("pass"); code,report=runtime.execute(["--allow-tf32"])
        self.assertEqual(code,0,report); self.assertEqual(report["status"],"passed")
        oracle=[row for row in runtime.calls if row["owner"]=="oracle" and row["tokens"]==2048]
        native=[row for row in runtime.calls if row["owner"]=="native" and row["tokens"]==2048]
        self.assertEqual(len(oracle),1) # one prefix/VJP oracle reused by decode, never a timed call
        for row in oracle:
            for key in ("x","p","initial"): self.assertEqual(row[key],native[0][key])
            self.assertFalse(row["options"]["allow_tf32"])
            self.assertEqual(row["options"]["recurrence"],"recurrent")
        oracle_grad=[row for row in runtime.grad_calls if row["owner"]=="oracle"]
        native_grad=[row for row in runtime.grad_calls if row["owner"]=="native"]
        self.assertEqual(len(oracle_grad),1)
        self.assertEqual(oracle_grad[0]["seeds"],native_grad[0]["seeds"])
        self.assertEqual(oracle_grad[0]["dtype"],"float64")
        self.assertTrue(any(m["reference_dtype"]=="float64" and m["actual_dtype"]=="float32" for m in runtime.metrics))
        self.assertFalse(any(runtime.float64_live_at_timing))


if __name__=="__main__":
    print("HOST-ONLY benchmark CLI/control-flow tests; no PyTorch/FLA/GPU numerical validation.",flush=True)
    unittest.main()
