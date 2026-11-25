"""Compare complete shared-loop attention against official FLA on a real GPU.

No installation, CPU numerical fallback or scalar-reference timing. Host wall
latency (synchronized) is the primary number; device events and allocator peaks
are supplementary. Each timed backward has a fresh graph prepared outside its
measured interval. Compilation/warmup and decode prompt prefill are excluded.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*fraction))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/shared_attn_speed.json"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 2048, 8192])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=96)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--conv-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--state-stride", type=int, default=2)
    parser.add_argument("--fla-chunk-size", type=int, choices=[16,32,64], default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--phases", nargs="+", choices=["prefill","backward","forward_backward","decode"],
                        default=["prefill","backward","forward_backward","decode"])
    parser.add_argument("--variants", nargs="+", choices=["native_baseline","native_reuse","native_overlap"],
                        default=["native_baseline","native_reuse","native_overlap"])
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if min(args.lengths+[args.repeats,args.decode_steps,args.chunk_size,args.state_stride])<1 or args.warmup<0:
        parser.error("lengths/repeats/chunks/stride/decode steps must be positive; warmup nonnegative")
    report = {"status":"starting", "gpu_executed":False,
              "baseline":"official FLA GDN operators + identical NVlabs attention shell",
              "dtype":"float32", "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "results":[], "accuracy_preflight":[], "python":platform.python_version(),
              "timing_contract":{
                  "primary":"per-call synchronized host wall time, including Python/launch/allocation/synchronization costs",
                  "event_ms":"device-event elapsed interval; not isolated sum of kernel times",
                  "forward_backward":"forward plus all input/parameter/cache gradients; optimizer excluded",
                  "backward":"fresh forward graph prepared and synchronized outside each timed backward",
                  "decode":"prompt prefill excluded; fixed cached prefix plus sequential one-token calls",
                  "compilation_and_warmup":"excluded for both implementations",
                  "native_binding":"synchronous at call boundaries; internal overlap is D2D, not TMA",
                  "training_memory_policy":"native boundary checkpoints/recompute versus ordinary FLA autograd",
                  "l2_policy":"native_reuse/overlap request scoped L2 preference; prior context limit is restored on return; cache is warm",
                  "memory_contract":"absolute peak includes resident correctness-oracle tensors; incremental peak subtracts measured pre-call allocations",
                  "bf16":"not implemented by this native backend; no cross-dtype comparison"}}
    try:
        missing=[name for name in ("torch","fla") if importlib.util.find_spec(name) is None]
        if missing:
            report.update(status="unavailable", missing_dependencies=missing)
            write_report(args.report,report)
            print("Unavailable: missing %s. Nothing installed; no GPU benchmark ran." % ", ".join(missing), file=sys.stderr)
            return 2
        import torch
        from shared_gdn.core import Config
        from .module import native_forward, make_flat_parameters, cache_shape, load_extension
        from .fla_reference import fla_loop, fla_metadata
        if not torch.cuda.is_available():
            report.update(status="unavailable", reason="torch.cuda.is_available() is false")
            write_report(args.report,report)
            return 2
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision("highest")
        load_extension()
        cfg=Config(args.dim,args.heads,args.key_dim,args.value_dim,args.loops,args.conv_size)
        report["configuration"]=asdict(cfg)
        report["environment"]={"torch":torch.__version__,"torch_cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(),"capability":list(torch.cuda.get_device_capability()),
            "fla":fla_metadata(), "torch_tf32":False,
            "fla_internal_precision":"FLA Triton kernels choose their own dot/solve precision; torch TF32 switch does not override it"}
        device=torch.device(args.device)
        rng=torch.Generator(device=device).manual_seed(args.seed)
        base_params=make_flat_parameters(cfg,device=device,dtype=torch.float32,seed=args.seed)
        variants=[("fla",False,False)]+[(name,name!="native_baseline",name=="native_overlap") for name in args.variants]

        def implementation(name,reuse,overlap,decode=False):
            if name=="fla":
                return lambda x,p,s: fla_loop(x,p,cfg,initial=s,mode="decode" if decode else "chunk",chunk_size=args.fla_chunk_size)
            return lambda x,p,s: native_forward(x,p,cfg,initial=s,
                chunk_size=1 if decode else args.chunk_size,state_stride=args.state_stride,
                cache_weights=reuse,overlap=overlap)

        def metrics(actual,expected,label,gradient=False):
            a=actual.detach().float(); e=expected.detach().float()
            err=(a-e).abs()
            atol,rtol=(2e-3,5e-3) if gradient else (5e-4,3e-3)
            torch.testing.assert_close(a,e,atol=atol,rtol=rtol,msg=label)
            return {"max_abs":err.max().item() if err.numel() else 0.0,
                    "relative_l2":(torch.linalg.vector_norm(a-e)/(torch.linalg.vector_norm(e)+1e-20)).item(),
                    "atol":atol,"rtol":rtol}

        def collect(fn,x,initial,dy,ds,need_grad):
            if not need_grad:
                with torch.inference_mode():
                    y,s=fn(x,base_params,initial)
                return (y,s),None
            xx=x.detach().clone().requires_grad_(); pp=base_params.detach().clone().requires_grad_()
            ii=initial.detach().clone().requires_grad_()
            y,s=fn(xx,pp,ii)
            grads=torch.autograd.grad((y,s),(xx,pp,ii),(dy,ds))
            return (y.detach(),s.detach()),grads

        for length in args.lengths:
            x=torch.randn((length,cfg.dim),device=device,generator=rng)*0.3
            initial=torch.zeros(cache_shape(cfg),device=device)
            dy=torch.randn(x.shape,device=device,generator=rng)*0.1
            ds=torch.randn(initial.shape,device=device,generator=rng)*0.05
            decode_x=torch.randn((args.decode_steps,cfg.dim),device=device,generator=rng)*0.3
            train_check=any(phase in args.phases for phase in ("backward","forward_backward"))
            reference,reference_grad=collect(implementation("fla",False,False),x,initial,dy,ds,train_check)
            report["gpu_executed"]=True
            for name,reuse,overlap in variants:
                fn=implementation(name,reuse,overlap)
                checked,grad=collect(fn,x,initial,dy,ds,train_check)
                accuracy={"variant":name,"length":length,"outputs":metrics(checked[0],reference[0],name+" y"),
                          "cache":metrics(checked[1],reference[1],name+" cache")}
                if train_check:
                    accuracy["gradients"]={key:metrics(a,e,name+" "+key,True)
                                           for key,a,e in zip(("dx","dparams","dinitial"),grad,reference_grad)}
                report["accuracy_preflight"].append(accuracy)
                del checked,grad
                # Decode correctness uses the SAME FLA-produced prompt cache.
                # Timed prefix cache construction uses each backend separately.
                if "decode" in args.phases:
                    with torch.inference_mode():
                        state_native=reference[1]; state_fla=reference[1]
                        for token in decode_x.split(1):
                            yn,state_native=implementation(name,reuse,overlap,True)(token,base_params,state_native)
                            yf,state_fla=implementation("fla",False,False,True)(token,base_params,state_fla)
                            metrics(yn,yf,name+" decode")
                            metrics(state_native,state_fla,name+" decode cache")
                    accuracy["decode_checked_tokens"]=args.decode_steps
                for phase in args.phases:
                    xx=pp=ii=None
                    if phase in ("backward","forward_backward"):
                        xx=x.detach().clone().requires_grad_(); pp=base_params.detach().clone().requires_grad_()
                        ii=initial.detach().clone().requires_grad_()
                    prompt_cache=None
                    if phase=="decode":
                        with torch.inference_mode():
                            _,prompt_cache=fn(x,base_params,initial)
                    def prepare():
                        if phase=="backward":
                            y,s=fn(xx,pp,ii)
                            return lambda: torch.autograd.grad((y,s),(xx,pp,ii),(dy,ds))
                        if phase=="forward_backward":
                            def train_step():
                                y,s=fn(xx,pp,ii)
                                return torch.autograd.grad((y,s),(xx,pp,ii),(dy,ds))
                            return train_step
                        if phase=="prefill":
                            def prefill():
                                with torch.inference_mode():
                                    return fn(x,base_params,initial)
                            return prefill
                        def decode():
                            with torch.inference_mode():
                                state=prompt_cache
                                step=implementation(name,reuse,overlap,True)
                                for token in decode_x.split(1):
                                    y,state=step(token,base_params,state)
                                return y,state
                        return decode
                    for _ in range(args.warmup):
                        call=prepare(); result=call(); torch.cuda.synchronize(); del result,call
                    wall,event=[],[]
                    peaks=[]; increments=[]; resident=[]
                    for _ in range(args.repeats):
                        call=prepare()
                        torch.cuda.synchronize()
                        allocated=torch.cuda.memory_allocated(); resident.append(allocated)
                        torch.cuda.reset_peak_memory_stats()
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        began=time.perf_counter(); start.record()
                        result=call()
                        end.record(); torch.cuda.synchronize()
                        wall.append((time.perf_counter()-began)*1e3)
                        event.append(start.elapsed_time(end))
                        peak=torch.cuda.max_memory_allocated()
                        peaks.append(peak); increments.append(max(0,peak-allocated))
                        del result,call
                    median=statistics.median(wall)
                    tokens=args.decode_steps if phase=="decode" else length
                    row={"variant":name,"phase":phase,"length":length,
                         "host_ms_median":median,"host_ms_p10":percentile(wall,.1),
                         "host_ms_p90":percentile(wall,.9),"event_ms_median":statistics.median(event),
                         "tokens_per_second":tokens*1000/median,"ms_per_token":median/tokens,
                         "peak_torch_allocated_bytes":max(peaks),"incremental_peak_bytes":max(increments),
                         "baseline_torch_allocated_bytes":max(resident),
                         "samples_host_ms":wall,"samples_event_ms":event,
                         "cache_weights":reuse,"overlap":overlap}
                    report["results"].append(row)
                    print("%s %s N=%d: %.4f ms" % (name,phase,length,median),flush=True)
                    write_report(args.report,report)
                    del xx,pp,ii,prompt_cache
            del reference,reference_grad
        fla_times={(r["phase"],r["length"]):r["host_ms_median"] for r in report["results"] if r["variant"]=="fla"}
        for row in report["results"]:
            row["speedup_vs_fla"]=fla_times[row["phase"],row["length"]]/row["host_ms_median"]
        report["status"]="passed"
        write_report(args.report,report)
        return 0
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        write_report(args.report,report)
        print(report["traceback"],file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
