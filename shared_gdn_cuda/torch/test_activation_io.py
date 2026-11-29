"""Real-GPU activation-copy routing and overlap regression; no installation.

Checks exact logical byte/call counters, train/no-grad agreement and all VJPs
with overlap off/on. This does not certify physical DRAM traffic or speed.
Existing batch/mixed/FLA suites remain the independent mathematical checks.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import traceback


def expected_counters(*,batch,length,dim,loops,window,tile,stride,state_size,element_size,training,overlap):
    group=min(batch,tile) if tile else batch
    chunks=(length+window-1)//window
    groups=(batch+group-1)//group
    eligible=sum(min(group,batch-first) for first in range(0,batch,group)
                 if min(group,batch-first)==1 or window>=length)
    direct_calls=sum(1 for first in range(0,batch,group)
                     if min(group,batch-first)==1 or window>=length)*chunks
    hidden=batch*length*dim*element_size
    direct=eligible*length*dim*element_size
    return {
        'hidden_checkpoint_calls':groups*chunks*loops-direct_calls if training else 0,
        'hidden_checkpoint_payload_bytes':loops*hidden-direct if training else 0,
        'hidden_prefetch_calls':groups*chunks*loops if training and overlap else 0,
        'hidden_prefetch_payload_bytes':loops*hidden if training and overlap else 0,
        'direct_final_calls':direct_calls,'direct_final_payload_bytes':direct,
        'initial_hidden_copy_payload_bytes':hidden if training else 0,
        'state_checkpoint_payload_bytes':loops*((chunks+stride-1)//stride)*batch*state_size*4 if training else 0,
        'module_recompute_calls':groups*chunks*loops if training else 0,
        'state_replay_calls':groups*loops*sum(block%stride for block in range(chunks)) if training else 0}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=Path('reports/activation_io_accuracy.json'))
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    report={'status':'running','gpu_executed':False,'cases':[],
            'contract':'same inputs/weights/options except overlap; logical binding payload counters are not DRAM measurements; no installs'}
    def save():
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        import torch
        if not torch.cuda.is_available():raise ImportError('CUDA-capable PyTorch unavailable')
        from shared_gdn.core import Config
        from .module import WeightCacheSession, native_forward, make_flat_parameters, cache_shape, load_extension
        from .fla_reference import state_size
        from .accuracy_metrics import tensor_metrics
        load_extension()
    except (ImportError,RuntimeError) as error:
        report.update(status='unavailable',reason=str(error));save();print('UNAVAILABLE: '+str(error));return 2
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    report['runtime']={'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
                       'capability':list(torch.cuda.get_device_capability())}
    # Contiguous, full-window batched, packed windows/tails, partial batch group,
    # one-loop no-scratch path and odd/even hidden-buffer reuse.
    shapes=[(1,1,1,16,0),(1,33,1,16,0),(1,33,2,16,0),(1,33,4,16,0),
            (3,17,1,32,0),(3,17,2,32,0),(3,33,1,16,0),(3,33,4,16,0),
            (3,33,4,16,1),(3,33,4,16,2)]
    failed=False
    for dtype_name in ('float32','bfloat16'):
        for batch,length,loops,window,tile in shapes:
            row={'dtype':dtype_name,'batch':batch,'length':length,'loops':loops,'window':window,'batch_tile':tile}
            try:
                cfg=Config(16,2,8,12,loops,4);dtype=getattr(torch,dtype_name)
                generator=torch.Generator(device='cpu').manual_seed(4187)
                def normal(shape,scale,dtype):
                    return (torch.randn(shape,generator=generator)*scale).to(device=args.device,dtype=dtype)
                base_x=normal((batch,length,cfg.dim),.2,dtype)
                base_p=make_flat_parameters(cfg,device=args.device,dtype=dtype,seed=4187)
                base_s=normal(cache_shape(cfg,batch),.01,torch.float32)
                dy=normal(base_x.shape,.1,dtype);ds=normal(base_s.shape,.1,torch.float32)
                results={};counts={}
                for training in (False,True):
                    for overlap in (False,True):
                        x,p,s=(value.detach().clone().requires_grad_(training) for value in (base_x,base_p,base_s))
                        with WeightCacheSession(p,overlap=overlap,cache_weights=False,prewarm_weights=False,
                                                gemm='cublas',matmul_precision='auto',recurrence='wy',wy_chunk_size=16) as session:
                            with torch.set_grad_enabled(training):
                                y,final=native_forward(x,p,cfg,initial=s,window_size=window,state_stride=2,batch_tile=tile,session=session)
                                values={'output':y.detach(),'cache':final.detach()}
                                if training:
                                    gradients=torch.autograd.grad((y,final),(x,p,s),(dy,ds))
                                    values.update(zip(('dx','dparams','dinitial'),(g.detach() for g in gradients)))
                            torch.cuda.synchronize()
                            stats=session.stats()
                        expected=expected_counters(batch=batch,length=length,dim=cfg.dim,loops=loops,
                            window=window,tile=tile,stride=2,state_size=state_size(cfg),element_size=x.element_size(),
                            training=training,overlap=overlap)
                        if stats.get('activation_io_schema')!=1:raise RuntimeError('Rebuild native extension: activation IO counters missing')
                        mismatch={k:{'actual':stats.get(k),'expected':v} for k,v in expected.items() if stats.get(k)!=v}
                        key=('train' if training else 'prefill')+('_overlap' if overlap else '_serial')
                        counts[key]={'passed':not mismatch,'expected':expected,'mismatch':mismatch}
                        results[key]=values
                checks={}
                for training in ('prefill','train'):
                    for name,actual in results[training+'_overlap'].items():
                        gradient=name.startswith('d')
                        mixed=dtype_name=='bfloat16'
                        atol=(.03 if mixed else 2e-3) if gradient else (.02 if mixed else 5e-4)
                        rtol=(.1 if mixed else 5e-3) if gradient else (.05 if mixed else 3e-3)
                        checks[training+'_'+name]=tensor_metrics(torch,actual,results[training+'_serial'][name],atol=atol,rtol=rtol,label=name)
                for name in ('output','cache'):
                    checks['train_vs_prefill_'+name]=tensor_metrics(torch,results['train_serial'][name],results['prefill_serial'][name],
                        atol=.02 if dtype_name=='bfloat16' else 5e-4,rtol=.05 if dtype_name=='bfloat16' else 3e-3,label=name)
                row.update(counters=counts,checks=checks,passed=all(c['passed'] for c in counts.values()) and all(c['passed'] for c in checks.values()))
            except Exception as error:
                row.update(passed=False,error=str(error),traceback=traceback.format_exc())
            failed|=not row['passed'];report['cases'].append(row);report['gpu_executed']=True
            print(json.dumps({k:v for k,v in row.items() if k not in ('counters','checks','traceback')},allow_nan=False),flush=True)
            save()
    report['status']='failed' if failed else 'passed';save();return 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
