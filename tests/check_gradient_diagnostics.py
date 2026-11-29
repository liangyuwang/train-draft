"""Stdlib diagnostics/routing contracts; no CUDA math or hardware is simulated."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from shared_gdn.core import Config
from shared_gdn_cuda.torch import diagnose_gradients as diag
from check_accuracy_metrics import Tensor,TORCH


class DiagnosticTensor(Tensor):
    def _new(self,values,shape=None):
        return DiagnosticTensor(values,self.shape if shape is None else shape,dtype=self.dtype,device=self.device)
    def double(self):return DiagnosticTensor(self.values,self.shape,dtype='torch.float64',device=self.device)
    def kthvalue(self,k):return types.SimpleNamespace(values=self._new([sorted(self.values)[k-1]],()))
    def topk(self,k):
        indices=sorted(range(len(self.values)),key=lambda i:self.values[i],reverse=True)[:k]
        return types.SimpleNamespace(indices=self._new(indices,(k,)))
    def tolist(self):return self.values
    def __float__(self):return float(self.item())


def tensor(values,shape=None):return DiagnosticTensor(values,shape,device='cpu')


class Shape:
    def __init__(self,shape,dtype='torch.bfloat16',tag=None):self.shape=shape;self.dtype=dtype;self.tag=tag
    def squeeze(self,axis):
        assert self.shape[axis]==1
        return Shape(self.shape[:axis]+self.shape[axis+1:],self.dtype,self.tag)
    def unsqueeze(self,axis):return Shape(self.shape[:axis]+(1,)+self.shape[axis:],self.dtype,self.tag)
    def contiguous(self):return self


class BindingSpy:
    def forward(self,*args):
        self.forward_args=args
        return Shape(args[0].shape,args[0].dtype,'y'),Shape(args[2].shape,'torch.float32','state'),'actual_tape','actual_checkpoints'
    def backward(self,*args):
        self.backward_args=args
        return Shape(args[3].shape,args[3].dtype,'dx'),Shape((19,),'torch.float32','raw_dw'),Shape(args[4].shape,'torch.float32','di')


class GradientDiagnosticChecks(unittest.TestCase):
    def test_nearest_rank_including_tail(self):
        self.assertEqual(diag.nearest_rank(1001,.999),1000)
        self.assertEqual(diag.nearest_rank(1,.5),1)
        self.assertEqual(diag.nearest_rank(4,.5),2)
        for n,q in ((0,.5),(1,0),(1,2),(1,float('nan'))):
            with self.assertRaises(ValueError):diag.nearest_rank(n,q)

    def test_exact_quantiles_do_not_interpolate(self):
        self.assertEqual(diag.quantiles(tensor([4.,1.,3.,2.])),{'0.5':2.,'0.9':4.,'0.99':4.,'0.999':4.})

    def test_distribution_is_diagnostic_and_strict_failure_remains(self):
        r=diag.error_profile(TORCH,tensor([.13,.01]),tensor([0.,0.]),dict(atol=.03,rtol=0),baseline=tensor([.029,.20]))
        self.assertFalse(r['passed']);self.assertTrue(r['valid'])
        self.assertEqual(r['pointwise_fla_envelope']['elements_outside'],1)
        self.assertTrue(r['pointwise_fla_envelope']['diagnostic_only'])
        self.assertLess(r['rms_error'],r['official_fla_vs_oracle']['rms_error'])
        self.assertEqual(r['worst_coordinates'][0]['local_flat_index'],0)
        json.dumps(r,allow_nan=False)

    def test_coordinate_mapping_preserves_parameter_offset(self):
        r=diag.error_profile(TORCH,tensor([0.,0.,.2,0.],(2,2)),tensor([0.]*4,(2,2)),dict(atol=.01,rtol=0),top_k=1,offset=100)
        w=r['worst_coordinates'][0]
        self.assertEqual((w['parameter_flat_index'],w['index']),(102,[1,0]))

    def test_empty_profile_is_valid_without_order_statistics(self):
        r=diag.error_profile(TORCH,tensor([]),tensor([]),dict(atol=.01,rtol=.1))
        self.assertTrue(r['passed']);self.assertNotIn('absolute_error_quantiles',r)

    def test_nonfinite_is_never_quantiled(self):
        r=diag.error_profile(TORCH,tensor([float('inf')]),tensor([0.]),dict(atol=.01,rtol=.1))
        self.assertFalse(r['valid']);self.assertNotIn('worst_coordinates',r)

    def test_baseline_invalid_is_reported_not_replaced(self):
        r=diag.error_profile(TORCH,tensor([.01]),tensor([0.]),dict(atol=.01,rtol=0),baseline=tensor([float('nan')]))
        self.assertFalse(r['official_fla_vs_oracle']['valid']);self.assertNotIn('pointwise_fla_envelope',r)

    def test_invalid_native_does_not_hide_finite_baseline(self):
        r=diag.error_profile(TORCH,tensor([float('nan')]),tensor([0.]),dict(atol=.01,rtol=0),baseline=tensor([0.]))
        self.assertFalse(r['valid']);self.assertTrue(r['official_fla_vs_oracle']['passed'])

    def test_budget_defaults_match_existing_benchmark(self):
        self.assertEqual(diag.budgets('bfloat16')['gradient'],dict(atol=.03,rtol=.1))
        self.assertEqual(diag.budgets('float32')['gradient'],dict(atol=.002,rtol=.005))
        self.assertEqual(diag.budgets('bfloat16')['forward'],dict(atol=.02,rtol=.05))

    def exercise_binding(self,batch,dtype):
        c=Config(4,1,2,3,4,2);spy=BindingSpy();params=Shape((19,),dtype);handle=object();opts={'recurrence':'wy'}
        r=diag.raw_vjp(spy,Shape((batch,33,4),dtype),params,Shape((4,batch,12),'torch.float32'),
                       Shape((batch,33,4),dtype),Shape((4,batch,12),'torch.float32'),c,
                       window=16,stride=2,options=opts,version=7,handle=handle,batch_tile=1)
        self.assertEqual(r['outputs'].shape,(batch,33,4));self.assertEqual(r['dinitial'].shape,(4,batch,12))
        self.assertEqual(r['dparams'].dtype,'torch.float32')
        a,b=spy.forward_args,spy.backward_args
        self.assertIs(a[10],handle);self.assertIs(b[11],handle)
        self.assertEqual(b[1:3],('actual_tape','actual_checkpoints'))
        self.assertEqual(a[5:10],(16,2,True,opts,7));self.assertEqual(b[7:11],(16,2,opts,7))
        self.assertEqual((a[-1],b[-1]),(1,1))
        return a,b

    def test_bf16_singleton_keeps_batched_binding(self):
        a,b=self.exercise_binding(1,'torch.bfloat16');self.assertEqual(a[0].shape,(1,33,4));self.assertEqual(b[3].shape,(1,33,4))

    def test_fp32_singleton_matches_public_squeeze(self):
        a,b=self.exercise_binding(1,'torch.float32');self.assertEqual(a[0].shape,(33,4));self.assertEqual(b[4].shape,(4,12))

    def test_fp32_multi_batch_keeps_axis(self):
        a,b=self.exercise_binding(3,'torch.float32');self.assertEqual(a[0].shape,(3,33,4));self.assertEqual(b[4].shape,(4,3,12))

    def test_autotuned_variant_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):diag.parse_args(['--variants','native_window_autotuned'])

    def test_grid_is_explicitly_bounded(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):diag.parse_args(['--batch-sizes','1','8','16','32'])
        a=diag.parse_args(['--loops','1','--seeds','7','--windows','16','32','--max-cases','6'])
        self.assertEqual(a.windows,[16,32])

    def test_duplicate_grid_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):diag.parse_args(['--seeds','1','1'])

    def test_missing_dependencies_exit_two_without_fake_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.json'
            with mock.patch.object(importlib.util,'find_spec',return_value=None):
                self.assertEqual(diag.main(['--report',str(path)]),2)
            report=json.loads(path.read_text())
            self.assertEqual(report['status'],'unavailable');self.assertFalse(report['gpu_executed'])
            self.assertEqual(report['cases'],[]);self.assertEqual(report['packages_installed'],[])

    def test_pointwise_envelope_overflow_is_json_safe_failure(self):
        r=diag.error_profile(TORCH,tensor([0.]),tensor([1e308]),dict(atol=1e308,rtol=0),baseline=tensor([-.7e308]))
        self.assertFalse(r['valid']);self.assertFalse(r['passed'])
        self.assertIn('overflow',r['error']);json.dumps(r,allow_nan=False)

    def test_projection_only_does_not_require_fla_or_extension(self):
        queried=[]
        def spec(name):queried.append(name);return object() if name=='torch' else None
        fake=types.SimpleNamespace(__version__='host-adapter',version=types.SimpleNamespace(cuda='host-adapter'),
            cuda=types.SimpleNamespace(is_available=lambda:True,set_device=lambda d:None,get_device_name=lambda:'host-adapter'),
            backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
                cudnn=types.SimpleNamespace(allow_tf32=True)),set_float32_matmul_precision=lambda mode:None)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'projection.json'
            with mock.patch.object(importlib.util,'find_spec',side_effect=spec),mock.patch.dict(sys.modules,{'torch':fake}), \
                 mock.patch.object(diag,'projection_case',return_value={'status':'passed','scope':'projection'}) as probe, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(diag.main(['--scopes','projection','--dtype','float32','--seeds','1','--report',str(path)]),0)
            report=json.loads(path.read_text())
            self.assertEqual(queried,['torch']);self.assertEqual(probe.call_count,1)
            self.assertFalse(report['runtime']['full_model_dependencies_used'])
            self.assertEqual(report['runtime']['projection_operands_dtype'],'bfloat16')
            self.assertNotIn('fla',report['runtime'])

    def test_no_cli_tolerance_override(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):diag.parse_args(['--grad-atol','2'])


if __name__=='__main__':unittest.main()
