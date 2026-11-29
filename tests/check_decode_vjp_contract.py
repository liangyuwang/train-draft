#!/usr/bin/env python3
"""Execute actual GPU-suite collectors with a host graph-contract adapter.

No numerical/GPU simulation: checks that FLA fused decode is inference-only,
its VJP reference uses full-sequence chunk, and native decode VJPs remain live.
"""
import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest


class Tensor:
    def __init__(self, shape, dtype="float32", graph=(), root=None):
        self.shape, self.dtype, self.graph = tuple(shape), dtype, tuple(graph)
        self.ndim = len(self.shape)
        self.root = self if root is None else root
    def detach(self): return Tensor(self.shape, self.dtype, (), self.root)
    def clone(self): return Tensor(self.shape, self.dtype, self.graph, self.root)
    def to(self, dtype): return Tensor(self.shape, dtype, self.graph, self.root)
    def requires_grad_(self, enabled): return self
    def contiguous(self): return self
    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        shape=[]
        for size, selector in zip(self.shape, index + (slice(None),)*(self.ndim-len(index))):
            if isinstance(selector, slice): shape.append(len(range(*selector.indices(size))))
        return Tensor(shape, self.dtype, self.graph, self.root)
    def split(self, size, dim=0):
        result=[]
        for start in range(0,self.shape[dim],size):
            shape=list(self.shape);shape[dim]=min(size,self.shape[dim]-start)
            result.append(Tensor(shape,self.dtype,self.graph,self.root))
        return tuple(result)


class Runtime:
    float32, float64 = "float32", "float64"
    def __init__(self):
        self.enabled=True;self.calls=[];self.grad_calls=[];self.native_options=[]
        self.cuda=SimpleNamespace(synchronize=lambda:None)
        self.autograd=SimpleNamespace(grad=self.grad)
    @contextmanager
    def set_grad_enabled(self, enabled):
        previous=self.enabled;self.enabled=enabled
        try: yield
        finally: self.enabled=previous
    def cat(self, tensors, dim=0):
        shape=list(tensors[0].shape);shape[dim]=sum(t.shape[dim] for t in tensors)
        return Tensor(shape,tensors[0].dtype,sum((t.graph for t in tensors),()))
    def stack(self, tensors, dim=0):
        shape=list(tensors[0].shape);shape.insert(dim,len(tensors))
        return Tensor(shape,tensors[0].dtype,sum((t.graph for t in tensors),()))
    def fla(self,x,p,cfg,initial,mode):
        if mode=="decode" and self.enabled:
            raise AssertionError("FLA fused decode executed with autograd enabled")
        self.calls.append(("fla",mode,self.enabled,x,p,initial))
        graph=("fla_"+mode,) if self.enabled else ()
        return Tensor(x.shape,x.dtype,graph),Tensor(initial.shape,initial.dtype,graph)
    def native(self,x,p,cfg,initial,session,**options):
        self.native_options.append(session.options | options)
        self.calls.append(("native","decode" if x.shape[-2]==1 else "prefill",self.enabled,x,p,initial))
        graph=("native_decode" if x.shape[-2]==1 else "native_prefill",) if self.enabled else ()
        return Tensor(x.shape,x.dtype,graph),Tensor(initial.shape,initial.dtype,graph)
    def grad(self,outputs,inputs,cotangents):
        outputs=(outputs,) if isinstance(outputs,Tensor) else outputs
        cotangents=(cotangents,) if isinstance(cotangents,Tensor) else cotangents
        assert self.enabled and len(outputs)==len(cotangents)
        for value,cotangent in zip(outputs,cotangents):
            assert value.graph and "fla_decode" not in value.graph
            assert value.shape==cotangent.shape and value.dtype==cotangent.dtype
        self.grad_calls.append((outputs,inputs,cotangents))
        return tuple(Tensor(t.shape,t.dtype,("gradient",)) for t in inputs)


class Session:
    def __init__(self,*args,**kwargs): self.options=dict(kwargs)
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def stats(self): return {"wy_forward_calls":0,"wy_backward_calls":0}


def collector(runtime, name):
    root=Path(__file__).resolve().parents[1]
    filename="test_wy.py" if name=="collect" else "test_mixed_precision.py"
    tree=ast.parse((root/"shared_gdn_cuda/torch"/filename).read_text())
    function=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
    namespace={"torch":runtime,"WeightCacheSession":Session,"native_forward":runtime.native,
               "fla_loop":runtime.fla,"nullcontext":nullcontext,"gradient_keys":("dx","dparams","dinitial"),
               "args":SimpleNamespace(wy_precision="bf16x6",parallel_param_grads=True,parallel_shell=True,
                                      wy_value_tile=8,wy_tensor_warps=4,param_grad_rows=128,
                                      wy_tensor_backward=True,wy_tensor_boundary=True,wy_parallel_solve=False,
                                      wy_core_precision="bf16x6")}
    exec(compile(ast.Module(body=[function],type_ignores=[]),filename,"exec"),namespace)
    return namespace[name]


class DecodeVJPContract(unittest.TestCase):
    def exercise(self,name,kind,batch,training,prefix,loss="both",evaluate_overrides=None):
        runtime=Runtime();run=collector(runtime,name)
        shape=(5,4) if name=="collect" and batch==1 else (batch,5,4)
        cache=(2,7) if len(shape)==2 else (2,batch,7)
        dtype="bfloat16" if name=="evaluate" else "float32"
        data=(Tensor(shape,dtype),Tensor((19,),dtype),Tensor(cache),Tensor(shape,dtype),Tensor(cache))
        options=dict(decode_prefix=prefix)
        if name=="collect":
            result,_=run(kind,SimpleNamespace(),data,window=32,micro=16,stride=2,train=training,**options)
        else:
            options.update(evaluate_overrides or {})
            result,_=run(kind,data,SimpleNamespace(),training=training,loss=loss,**options)
        candidate = kind == ("wy" if name == "collect" else "native")
        expected = (dict(wy_value_tile=8,wy_tensor_warps=4,param_grad_rows=128,
                         wy_precision="bf16x6",parallel_param_grads=True,parallel_shell=True) if candidate else
                    dict(wy_value_tile=0,wy_tensor_warps=1,param_grad_rows=256,
                         wy_precision="fp32",parallel_param_grads=False,parallel_shell=False))
        expected.update(evaluate_overrides or {})
        for actual in runtime.native_options:
            for key,value in expected.items(): self.assertEqual(actual[key],value)
        grad_keys={"dx","dweight" if name=="collect" else "dparams","dinitial"}
        self.assertEqual(grad_keys.intersection(result),grad_keys if training else set())
        self.assertEqual(len(runtime.grad_calls),int(training))
        fla=[c for c in runtime.calls if c[0]=="fla"]
        if kind=="fla":
            self.assertTrue(fla)
            if prefix is not None:
                self.assertEqual(sum(c[1]=="decode" for c in fla),2)
                self.assertTrue(all(not c[2] for c in fla if c[1]=="decode"))
                # The real decode cache/output survive in the returned results.
                self.assertFalse(result["output" if name=="collect" else "outputs"].graph)
                if training:
                    full=fla[-1]
                    self.assertEqual(full[1:3],("chunk",True))
                    self.assertEqual(full[3].shape,shape)
                    leaves=runtime.grad_calls[0][1]
                    self.assertIs(full[3],leaves[0]);self.assertIs(full[4],leaves[1]);self.assertIs(full[5],leaves[2])
                    self.assertEqual(full[3].root,data[0]);self.assertEqual(full[4].root,data[1]);self.assertEqual(full[5].root,data[2])
                    self.assertTrue(all(v.graph==("fla_chunk",) for v in runtime.grad_calls[0][0]))
                else: self.assertFalse(any(c[2] for c in fla))
            else:
                self.assertEqual(len(fla),1);self.assertEqual(fla[0][1:3],("chunk",training))
        elif training and prefix is not None:
            self.assertTrue(any(c[1]=="decode" and c[2] for c in runtime.calls))
            self.assertTrue(any("native_decode" in v.graph for v in runtime.grad_calls[0][0]))
        if training:
            expected=("float64",)*3 if kind=="oracle" else (dtype,dtype,"float32")
            self.assertEqual(tuple(t.dtype for t in runtime.grad_calls[0][1]),expected)
        return runtime
    def test_wy_collectors(self):
        for kind in ("fla","oracle","recurrent","strict_wy","wy"):
            for batch in (1,3):
                for training in (False,True):
                    for prefix in (None,3):
                        with self.subTest(kind=kind,batch=batch,training=training,prefix=prefix):
                            self.exercise("collect",kind,batch,training,prefix)
    def test_mixed_strict_control_keeps_default_knobs(self):
        self.exercise("evaluate","native",3,True,3,evaluate_overrides=dict(
            wy_precision="fp32",parallel_param_grads=False,parallel_shell=False,
            wy_value_tile=0,wy_tensor_warps=1,param_grad_rows=256))

    def test_mixed_collectors_and_loss_cotangents(self):
        for kind in ("fla","oracle","serial","native"):
            for batch in (1,3):
                for training in (False,True):
                    for prefix in (None,3):
                        for loss in ("both","terminal","output"):
                            with self.subTest(kind=kind,batch=batch,training=training,prefix=prefix,loss=loss):
                                self.exercise("evaluate",kind,batch,training,prefix,loss)


class WYCoreAccuracyContract(unittest.TestCase):
    """Exercise the real pure acceptance helper, without torch/GPU imports."""
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[1]/'shared_gdn_cuda/torch/test_wy_core.py'
        tree=ast.parse(path.read_text())
        helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='case_passes')
        namespace={}
        exec(compile(ast.Module(body=[helper],type_ignores=[]),str(path),'exec'),namespace)
        cls.accept=staticmethod(namespace['case_passes'])

    @staticmethod
    def row(policy, decode=False):
        def metrics():
            return {key:{'valid':True,'passed':True} for key in ('outputs','cache')}
        row={'strict_passed':False,'prefill_vs_training_forward':metrics(),
             policy:metrics(),'prefill_'+policy:metrics()}
        if decode:
            row.update(decode_vs_full=metrics())
            row['decode_'+policy]=metrics()
        return row

    def test_selected_policy_retains_strict_failure_diagnostic(self):
        for policy in ('fla_comparable','fla_distribution'):
            row=self.row(policy)
            self.assertTrue(self.accept(row,policy))
            self.assertFalse(row['strict_passed'])
            self.assertNotIn('decode_vs_full',row)

    def test_prefill_mismatch_cannot_be_overridden_by_policy(self):
        for policy in ('fla_comparable','fla_distribution'):
            for field in ('valid','passed'):
                with self.subTest(policy=policy,field=field):
                    row=self.row(policy)
                    row['prefill_vs_training_forward']['outputs'][field]=False
                    self.assertFalse(self.accept(row,policy))

    def test_prefill_is_mandatory_even_without_decode(self):
        for policy in ('strict','fla_comparable','fla_distribution'):
            for bad_group in (None,{}, {'outputs':{'valid':True,'passed':True}}):
                with self.subTest(policy=policy,bad_group=bad_group):
                    row=self.row(policy);row['strict_passed']=True
                    if bad_group is None:del row['prefill_vs_training_forward']
                    else:row['prefill_vs_training_forward']=bad_group
                    self.assertFalse(self.accept(row,policy))

    def test_tested_decode_requires_full_invariant_and_policy_checks(self):
        for policy in ('fla_comparable','fla_distribution'):
            self.assertTrue(self.accept(self.row(policy,True),policy,decode_tested=True))
            for group in ('decode_vs_full','decode_'+policy):
                for missing in (False,True):
                    with self.subTest(policy=policy,group=group,missing=missing):
                        row=self.row(policy,True)
                        if missing:del row[group]
                        else:row[group]['cache']['passed']=False
                        self.assertFalse(self.accept(row,policy,decode_tested=True))

    def test_required_policy_groups_cannot_be_empty(self):
        for policy in ('fla_comparable','fla_distribution'):
            for name in (policy,'prefill_'+policy):
                row=self.row(policy);row[name]={}
                self.assertFalse(self.accept(row,policy))

    def test_strict_verdict_remains_required(self):
        row=self.row('strict')
        self.assertFalse(self.accept(row,'strict'))
        row['strict_passed']=True
        self.assertTrue(self.accept(row,'strict'))
        self.assertFalse(self.accept(row,'strict',decode_tested=True))
        with self.assertRaises(ValueError):self.accept(row,'unknown')


if __name__=="__main__":
    print("HOST ONLY: actual collectors and graph/dtype/cotangent contracts; no torch/FLA/CUDA numeric validation.",flush=True)
    unittest.main()
