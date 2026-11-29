#!/usr/bin/env python3
"""Dependency-free regressions for shared dW rounding, not GPU measurements.

Small exact BF16 operands demonstrate two distinct errors in the former path.
A minimal numeric torch adapter executes the REAL dweight_product and custom
Function methods. It does not model CUDA kernels, throughput, or FLA accuracy.
"""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import math
import io
import json
import tempfile
from pathlib import Path
import struct
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared_gdn_cuda.torch import fla_schedule_precision as precision


def fp32(number):
    return struct.unpack('<f',struct.pack('<f',number))[0]


def bf16(number):
    bits=struct.unpack('<I',struct.pack('<f',number))[0]
    bits=(bits+0x7fff+((bits>>16)&1)) & 0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]


class Tensor:
    def __init__(self,values,shape,dtype='bfloat16'):
        self.shape=tuple(shape); self.dtype=dtype
        convert=bf16 if dtype=='bfloat16' else fp32
        self.values=[convert(v) for v in values]
        assert len(self.values)==math.prod(shape)
    def reshape(self,*shape):
        if -1 in shape:
            known=math.prod(n for n in shape if n!=-1)
            shape=tuple(len(self.values)//known if n==-1 else n for n in shape)
        return Tensor(self.values,shape,self.dtype)
    def transpose(self,a,b):
        assert (a,b)==(0,1) and len(self.shape)==2
        m,n=self.shape
        return Tensor([self.values[i*n+j] for j in range(n) for i in range(m)],(n,m),self.dtype)
    def float(self): return Tensor(self.values,self.shape,'float32')
    def __matmul__(self,other): return product(self,other,self.dtype)
    def __setitem__(self,index,value):
        row,column=index
        self.values[row*self.shape[1]+column]=bf16(value) if self.dtype=='bfloat16' else fp32(value)


def product(a,b,dtype):
    assert len(a.shape)==2 and len(b.shape)==2
    m,k=a.shape; kk,n=b.shape; assert k==kk
    return Tensor([math.fsum(a.values[i*k+l]*b.values[l*n+j] for l in range(k))
                   for i in range(m) for j in range(n)],(m,n),dtype)


class Runtime(types.ModuleType):
    float32='float32'; bfloat16='bfloat16'
    def __init__(self,mode='supported'):
        super().__init__('torch'); self.mode=mode; self.calls=[]; self.grad_enabled=True
        self.autograd=types.SimpleNamespace(Function=type('Function',(),{}))
        self.cuda=types.SimpleNamespace(device=lambda device:nullcontext(),synchronize=lambda device:None)
    def no_grad(self): return nullcontext()
    def is_grad_enabled(self): return self.grad_enabled
    def ones(self,shape,*,device,dtype): return Tensor([1]*math.prod(shape),shape,dtype)
    def equal(self,a,b): return a.shape==b.shape and a.dtype==b.dtype and a.values==b.values
    def mm(self,a,b,**kwargs):
        self.calls.append(('mm',a.dtype,b.dtype,dict(kwargs)))
        if kwargs and self.mode=='unsupported': raise TypeError('unexpected keyword argument out_dtype')
        if kwargs and self.mode=='oom': raise RuntimeError('CUDA out of memory')
        result=product(a,b,kwargs.get('out_dtype',a.dtype))
        if kwargs and self.mode=='wrong': result.values[0]+=1
        return result
    def matmul(self,a,b):
        self.calls.append(('matmul',a,b))
        flat=a.reshape(-1,a.shape[-1]); result=product(flat,b,a.dtype)
        return result.reshape(*a.shape[:-1],b.shape[-1])


class Context:
    def __init__(self,needs=(True,True,False,False)): self.needs_input_grad=needs
    def save_for_backward(self,*args): self.saved_tensors=args


class PrecisionRegressions(unittest.TestCase):
    def test_shared_bf16_accumulation_loses_small_contributions(self):
        partials=[256.,1.,-256.,1.]
        old=0.
        for item in partials: old=bf16(old+bf16(item))
        self.assertEqual(old,1.)
        self.assertEqual(sum(map(fp32,partials)),2.)
        # Merely changing reduction order changes the old shared gradient.
        reordered=0.
        for item in (256.,-256.,1.,1.): reordered=bf16(reordered+bf16(item))
        self.assertEqual(reordered,2.)
        self.assertGreater(abs(old-2.),.03+.10*2.)

    def test_fp32_accumulator_cannot_recover_already_rounded_gemm_partials(self):
        runtime=Runtime()
        x=Tensor([256.,.75,-256.,0.],(4,1)); go=Tensor([1.,1.,1.,1.],(4,1))
        true=precision.dweight_product(runtime,go,x,'bf16_mm_fp32_output').values[0]
        partials=[]
        for start in (0,2):
            partials.append(precision.dweight_product(runtime,Tensor(go.values[start:start+2],(2,1)),
                Tensor(x.values[start:start+2],(2,1)),'bf16_mm_fp32_output').values[0])
        self.assertEqual(partials,[256.75,-256.])
        self.assertEqual(true,.75)
        self.assertEqual(sum(partials),true)
        self.assertEqual(sum(bf16(partial) for partial in partials),0.)
        self.assertGreater(abs(true),.03+.10*abs(true))

    def test_real_dweight_product_reduces_batch_and_time_with_correct_orientation(self):
        go=Tensor([1,2,3,4,5,6,7,8],(2,2,2))
        x=Tensor([1,2,3,4,5,6,7,8,9,10,11,12],(2,2,3))
        expected=[118.,134.,150.,140.,160.,180.]
        for backend in ('bf16_mm_fp32_output','fp32_gemm_fallback'):
            runtime=Runtime(); got=precision.dweight_product(runtime,go,x,backend)
            self.assertEqual(got.shape,(2,3)); self.assertEqual(got.dtype,'float32')
            self.assertEqual(got.values,expected)
            if backend=='bf16_mm_fp32_output':
                self.assertEqual(runtime.calls[-1][1:],('bfloat16','bfloat16',{'out_dtype':'float32'}))
            else: self.assertEqual(runtime.calls[-1][1:],('float32','float32',{}))

    def test_unknown_backend_is_not_a_silent_precision_fallback(self):
        with self.assertRaises(ValueError):
            precision.dweight_product(Runtime(),Tensor([1],(1,1)),Tensor([1],(1,1)),'unknown')

    def run_function(self,needs=(True,True,False,False)):
        runtime=Runtime(); functional=types.ModuleType('torch.nn.functional'); calls=[]
        def linear(inputs,weight):
            calls.append((inputs,weight))
            return product(inputs.reshape(-1,inputs.shape[-1]),weight.transpose(0,1),inputs.dtype)
        functional.linear=linear
        x=Tensor([256.,.75],(2,1)); storage=Tensor([.5],(1,1)); master=storage.float()
        ctx=Context(needs); precision._linear_function.cache_clear()
        with patch.dict(sys.modules,{'torch':runtime,'torch.nn.functional':functional}):
            function=precision._linear_function()
            y=function.forward(ctx,x,master,storage,'bf16_mm_fp32_output')
            grads=function.backward(ctx,Tensor([1.,1.],(2,1)))
        precision._linear_function.cache_clear()
        return runtime,calls,x,storage,master,ctx,y,grads

    def test_custom_function_reuses_forward_storage_and_returns_fp32_dweight(self):
        runtime,calls,x,storage,master,ctx,y,grads=self.run_function()
        self.assertIs(calls[0][0],x); self.assertIs(calls[0][1],storage)
        self.assertIs(ctx.saved_tensors[0],x); self.assertIs(ctx.saved_tensors[1],storage)
        self.assertIs(ctx.saved_tensors[2],master)
        self.assertEqual(y.dtype,'bfloat16')
        dx,dw,dstorage,dbackend=grads
        self.assertEqual(dx.dtype,'bfloat16'); self.assertEqual(dx.values,[.5,.5])
        self.assertEqual(dw.dtype,'float32'); self.assertEqual(dw.values,[256.75])
        self.assertIsNone(dstorage); self.assertIsNone(dbackend)

    def test_custom_function_honors_requested_gradients(self):
        runtime,*_,grads=self.run_function((False,True,False,False))
        self.assertIsNone(grads[0]); self.assertFalse(any(c[0]=='matmul' for c in runtime.calls))
        runtime,*_,grads=self.run_function((True,False,False,False))
        self.assertIsNone(grads[1]); self.assertFalse(any(c[0]=='mm' for c in runtime.calls))

    def test_probe_selects_supported_or_explicit_fallback_before_timing(self):
        for mode,backend in [('supported','bf16_mm_fp32_output'),('unsupported','fp32_gemm_fallback')]:
            with patch.object(precision,'_BACKENDS',{}),patch.object(precision,'_device_key',return_value='cuda:0'):
                runtime=Runtime(mode)
                info=precision.configure_precision(runtime,'cuda:0')
                self.assertEqual(info['projection_dweight'],backend)
                self.assertEqual(info['probe'],'passed')
                count=len(runtime.calls)
                self.assertEqual(precision.configure_precision(runtime,'cuda:0'),info)
                self.assertEqual(len(runtime.calls),count)

    def test_probe_wrong_result_and_oom_are_fatal(self):
        for mode in ('wrong','oom'):
            with patch.object(precision,'_BACKENDS',{}),patch.object(precision,'_device_key',return_value='cuda:0'):
                with self.assertRaises(RuntimeError): precision.configure_precision(Runtime(mode),'cuda:0')
                self.assertEqual(precision._BACKENDS,{})

    def test_inference_wrapper_calls_same_bf16_linear_without_custom_function(self):
        runtime=Runtime(); runtime.grad_enabled=False
        functional=types.ModuleType('torch.nn.functional'); calls=[]
        functional.linear=lambda inputs,storage:calls.append((inputs,storage)) or 'same_forward'
        inputs=Tensor([1],(1,1)); storage=Tensor([2],(1,1)); master=storage.float()
        with patch.dict(sys.modules,{'torch':runtime,'torch.nn.functional':functional}), \
             patch.object(precision,'_linear_function',side_effect=AssertionError('inference must bypass custom autograd')):
            self.assertEqual(precision.linear_fp32_dweight(inputs,master,storage,'unused'),'same_forward')
        self.assertIs(calls[0][0],inputs); self.assertIs(calls[0][1],storage)

    def test_no_probe_for_legacy_diagnostic_contract(self):
        self.assertEqual(precision.configure_precision(Runtime(),'cuda:0','bf16')['probe'],'not_required')


class DiagnosticContracts(unittest.TestCase):
    def test_requested_multiwindow_defaults_and_unchanged_budgets(self):
        from shared_gdn_cuda.torch import test_fla_schedule_gradients as diagnostic
        args=diagnostic.parse_args([])
        self.assertEqual((args.length,args.window_size,args.loops),(8192,2048,[1,4,16]))
        self.assertEqual(args.scopes,['projection','core','full'])
        self.assertEqual(diagnostic.BUDGETS,{'forward':{'atol':.02,'rtol':.05},'gradient':{'atol':.03,'rtol':.10}})

    def test_legacy_gradient_error_does_not_hide_forward_change_or_fail_corrected_gate(self):
        from shared_gdn_cuda.torch import test_fla_schedule_gradients as diagnostic
        class Leaf:
            def __init__(self): self.requires_grad=False
            def detach(self): return Leaf()
            def requires_grad_(self,flag): self.requires_grad=flag; return self
        storage=Leaf(); workload={'weight_storage':storage,'params':'fp32_master'}
        values={name:0 for name in ('output','cache','dx','dparams','dinitial')}
        for forward_ok in (True,False):
            with patch.object(diagnostic,'snapshot',return_value=values) as snapshots, \
                 patch.object(diagnostic,'exact_tensor_metrics',return_value={'passed':forward_ok}), \
                 patch.object(diagnostic,'tensor_metrics',return_value={'passed':False}):
                result=diagnostic.forward_preservation(None,workload,None,64)
            self.assertEqual(result['passed'],forward_ok)
            self.assertFalse(result['legacy_gradient_is_gate'])
            self.assertFalse(storage.requires_grad)
            legacy=snapshots.call_args_list[1].args[1]
            self.assertIsNot(legacy['params'],storage)
            self.assertTrue(legacy['params'].requires_grad)

    def test_installed_api_failure_is_failed_but_missing_fla_is_unavailable(self):
        from shared_gdn_cuda.torch import test_fla_schedule_gradients as diagnostic
        fake=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True))
        unsupported=RuntimeError('Installed official FLA has unsupported signature')
        missing=RuntimeError('Official FLA needs missing import fla')
        missing.__cause__=ModuleNotFoundError('fla')
        for error,code,status in ((unsupported,1,'failed'),(missing,2,'unavailable')):
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'report.json'
                with patch.dict(sys.modules,{'torch':fake}),patch.object(diagnostic,'_dependencies',side_effect=error), \
                     redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                    result=diagnostic.main(['--report',str(path)])
                report=json.loads(path.read_text())
            self.assertEqual(result,code); self.assertEqual(report['status'],status)
            self.assertFalse(report['gpu_executed']); self.assertEqual(report['cases'],[])

    def test_missing_torch_reports_unavailable_not_fake_gradient_pass(self):
        from shared_gdn_cuda.torch import test_fla_schedule_gradients as diagnostic
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'report.json'
            with patch.dict(sys.modules,{'torch':None}),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                code=diagnostic.main(['--report',str(path)])
            report=json.loads(path.read_text())
        self.assertEqual(code,2); self.assertEqual(report['status'],'unavailable')
        self.assertFalse(report['gpu_executed']); self.assertEqual(report['cases'],[])


if __name__=='__main__':
    unittest.main()
