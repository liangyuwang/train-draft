"""Replay measured native plans; collect real kernel counters and copy timelines.

Standard library only. Never installs dependencies, retunes, changes tolerances,
uses profiler wall time as benchmark latency, or substitutes capacity for traffic.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import uuid

from .fla_schedule_traffic import REQUIRED_METRICS, discover_metrics, parse_ncu_csv, TrafficError

SCHEMA = 1
RANGE_PREFIX = 'gdn_steady'
NSYS_DOC = 'https://docs.nvidia.com/nsight-systems/AnalysisGuide/'
OPTIONAL_METRICS = ('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',
                    'sm__throughput.avg.pct_of_peak_sustained_elapsed',
                    'dram__throughput.avg.pct_of_peak_sustained_elapsed',
                    'lts__throughput.avg.pct_of_peak_sustained_elapsed', 'gpu__time_duration.sum')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    root=Path(__file__).resolve().parents[2]
    paths=sorted({p for base in ('shared_gdn_cuda/include','shared_gdn_cuda/src','shared_gdn_cuda/torch','shared_gdn')
                  for p in (root/base).rglob('*') if p.is_file() and p.suffix in ('.py','.cpp','.cu','.cuh','.hpp')})
    hashes={str(p.relative_to(root)):sha(p) for p in paths}
    return {'sha256':hashes,'combined_sha256':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()}


def resolve_row(path,variant,phase,length,batch,*,allow_diagnostic=False):
    path=Path(path)
    report=json.loads(path.read_text())
    if report.get('status') in (None,'starting','running','unavailable'):
        raise TrafficError('Benchmark must have completed; partial/running/unavailable reports cannot qualify profiling')
    if report.get('source_identity') != source_identity():
        raise TrafficError('Benchmark source_identity missing or differs; rerun benchmark on these sources')
    rows=[r for r in report.get('results',[]) if (r.get('variant'),r.get('phase'),r.get('length'),r.get('batch_size'))==(variant,phase,length,batch)]
    if len(rows)!=1: raise TrafficError('Expected exactly one measured benchmark row')
    row=rows[0]
    is_fla=variant=='fla'
    if not is_fla and (not isinstance(row.get('native_options'),dict) or not isinstance(row.get('native_schedule'),dict)):
        raise TrafficError('Measured native row lacks explicit options/schedule')
    if variant=='native_batch_serial': raise TrafficError('Serial batch uses a different Python loop; not supported by this native replay')
    args=report['arguments']
    for key in ('samples_host_ms','samples_event_ms'):
        values=row.get(key,[])
        if len(values)!=args['repeats'] or not all(isinstance(v,(int,float)) and math.isfinite(v) and v>0 for v in values):
            raise TrafficError('Incomplete or invalid benchmark timing samples')
    if row.get('measurement_complete') is False: raise TrafficError('Incomplete measured row')
    qualified=(row.get('baseline_accuracy_passed') if is_fla else row.get('policy_accuracy_passed')
               if args.get('accuracy_policy') in ('fla_comparable','fla_distribution') else row.get('native_accuracy_passed'))
    qualified = bool(qualified) and row.get('accuracy_passed',True) is True
    if not qualified and not allow_diagnostic:
        raise TrafficError('Selected implementation accuracy failed; use --allow-diagnostic explicitly for diagnostic profiling')
    if not is_fla and phase=='decode' and not isinstance(row.get('native_prompt_schedule'),dict):
        raise TrafficError('Decode row lacks native_prompt_schedule; rerun current benchmark')
    return {'benchmark_path':str(path.resolve()),'benchmark_sha256':sha(path),
            'source_identity':report['source_identity'],'configuration':report['configuration'],
            'arguments':args,'environment':report['environment'],'row':row,
            'implementation':'official_fla' if is_fla else 'native',
            'accuracy_qualified':bool(qualified),
            'native_accuracy_qualified':None if is_fla else bool(qualified),
            'classification':('official_fla_accuracy_qualified' if is_fla else 'native_accuracy_qualified') if qualified else 'diagnostic_accuracy_failed'}


def replay_arguments(frozen):
    row=frozen['row']; original=frozen['arguments']
    result={k:frozen['configuration'][k] for k in ('dim','heads','key_dim','value_dim','loops','conv_size')}
    result.update(dtype=row['dtype'],phase=row['phase'],length=row['length'],batch_size=row['batch_size'],
                  decode_steps=original['decode_steps'],seed=original['seed'],device=original['device'])
    if row['variant']=='fla':
        result.update(fla_chunk_size=original['fla_chunk_size'],allow_tf32=original.get('allow_tf32',False),
                      matmul_precision=original.get('matmul_precision','auto'))
        return result
    result.update(row['native_prompt_schedule'] if row['phase']=='decode' else row['native_schedule'])
    # Validation/torch flags must also match; backend options are passed verbatim.
    result.update({k:v for k,v in row['native_options'].items() if k!='parallel_recurrence'})
    result['serial_recurrence']=not row['native_options'].get('parallel_recurrence',True)
    return result


def verify_runtime(frozen,environment,extension=None):
    old=frozen['environment']
    for key in ('torch','torch_cuda','gpu','capability'):
        if old.get(key)!=environment.get(key): raise TrafficError('Profiler runtime mismatch: '+key)
    if frozen['row']['variant']=='fla':
        if not old.get('fla') or old['fla']!=environment.get('fla'):
            raise TrafficError('Official FLA source/precision metadata differs from benchmark')
        return
    if old.get('native_binding_api_version')!=extension.binding_api_version():
        raise TrafficError('Native binding API differs from benchmark')
    filename=getattr(extension,'__file__',None)
    if not filename or old.get('native_extension_sha256')!=sha(filename):
        raise TrafficError('Native binary digest missing/different from benchmark')


def union(intervals):
    out=[]
    for begin,end in sorted(intervals):
        if end<=begin: continue
        if out and begin<=out[-1][1]: out[-1]=(out[-1][0],max(end,out[-1][1]))
        else: out.append((begin,end))
    return out


def duration(intervals):
    return sum(e-b for b,e in union(intervals))


def intersection(left,right):
    a,b=union(left),union(right); i=j=0; total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]: i+=1
        else: j+=1
    return total


def timeline_sqlite(path,range_name,device_id=0):
    """Scoped GPU intervals, process/device/context qualified; timestamps are ns.

    The entry point synchronizes inside the NVTX range, including transfer work.
    Missing schemas fail rather than returning fabricated zero traffic.
    """
    con=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)
    con.row_factory=sqlite3.Row
    try:
        tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        def columns(name):
            return {r[1] for r in con.execute('PRAGMA table_info("'+name+'")')}
        def require(name,fields):
            if name not in tables or not set(fields)<=columns(name):
                raise TrafficError('Unsupported/missing Nsight SQLite table: '+name+' requires '+str(fields))
        require('NVTX_EVENTS',('start','end','globalTid'))
        strings={r['id']:r['value'] for r in con.execute('SELECT id,value FROM StringIds')} if 'StringIds' in tables else {}
        ranges=[]
        for rr in con.execute('SELECT * FROM NVTX_EVENTS'):
            rr=dict(rr); name=rr.get('text') or strings.get(rr.get('textId'))
            if name==range_name and rr.get('end') is not None: ranges.append(rr)
        if len(ranges)!=1: raise TrafficError('Expected exactly one completed unique NVTX steady range')
        rr=ranges[0]; start,end=rr['start'],rr['end']
        if not isinstance(start,int) or not isinstance(end,int) or end<=start: raise TrafficError('Invalid NVTX range timestamps')
        pid=rr['globalTid'] & ~0xFFFFFF
        kernel_table='CUPTI_ACTIVITY_KIND_KERNEL' if 'CUPTI_ACTIVITY_KIND_KERNEL' in tables else 'CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL'
        require(kernel_table,('start','end','globalPid','deviceId','contextId','streamId'))
        def selected(table):
            return [dict(r) for r in con.execute('SELECT * FROM "'+table+'" WHERE globalPid=? AND deviceId=? AND start<? AND end>?',(pid,device_id,end,start))]
        kernels=selected(kernel_table)
        if not kernels: raise TrafficError('No kernels in the scoped process/device range')
        contexts={k['contextId'] for k in kernels}
        if len(contexts)!=1:
            raise TrafficError('Multiple CUDA contexts in the scope; cannot attribute one native workload safely')
        # Missing memcpy table means nsys exported no memcpy activity at all,
        # which is meaningful only after the kernel/NVTX schema validated.
        copies=[]
        if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables:
            require('CUPTI_ACTIVITY_KIND_MEMCPY',('start','end','globalPid','deviceId','contextId','streamId','bytes','copyKind'))
            copies=[r for r in selected('CUPTI_ACTIVITY_KIND_MEMCPY') if r['contextId'] in contexts]
        for row in kernels+copies:
            if not isinstance(row['start'],int) or not isinstance(row['end'],int) or row['end']<=row['start']:
                raise TrafficError('Invalid GPU activity timestamps')
        if any(not isinstance(row['bytes'],int) or row['bytes']<0 for row in copies):
            raise TrafficError('Invalid memcpy payload size')
        def clipped(rows): return [(max(start,r['start']),min(end,r['end'])) for r in rows]
        ki,ci=clipped(kernels),clipped(copies)
        d2d=[r for r in copies if r['copyKind']==8]; di=clipped(d2d)
        partial=any(r['start']<start or r['end']>end for r in copies)
        partial_k=any(r['start']<start or r['end']>end for r in kernels)
        intersection_ns=intersection(ki,di); copy_ns=duration(di)
        grouped={}
        for row in kernels:
            name=strings.get(row.get('demangledName'),strings.get(row.get('shortName'),'name_unavailable'))
            item=grouped.setdefault(name,{'kernel':name,'invocations':0,'summed_duration_ns':0})
            item['invocations']+=1; item['summed_duration_ns']+=min(end,row['end'])-max(start,row['start'])
        groups={}
        for row in copies:
            group=groups.setdefault(str(row['copyKind']),{'invocations':0,'whole_record_logical_bytes':0})
            group['invocations']+=1; group['whole_record_logical_bytes']+=row['bytes']
        busy=duration(ki+ci)
        return {'kind':'measured_nsys_timeline','scope_verified':True,'nvtx_range':range_name,
                'serialized_global_pid':pid,'device_id':device_id,'context_ids':sorted(contexts),
                'range_duration_ns':end-start,'kernel_invocations':len(kernels),
                'kernel_sum_ns':sum(e-b for b,e in ki),'kernel_union_ns':duration(ki),
                'copy_invocations':len(copies),'copy_sum_ns':sum(e-b for b,e in ci),'copy_union_ns':duration(ci),
                'd2d_invocations':len(d2d),'d2d_union_ns':copy_ns,'copy_compute_intersection_ns':intersection_ns,
                'd2d_time_overlapped_fraction':intersection_ns/copy_ns if copy_ns else None,
                'logical_copy_bytes':None if partial else sum(r['bytes'] for r in copies),
                'logical_d2d_bytes':None if partial else sum(r['bytes'] for r in d2d),
                'uncovered_kernel_copy_time_ns':end-start-busy,
                'activity_bounds_clipped':partial or partial_k,'copy_kinds':groups,
                'kernels':sorted(grouped.values(),key=lambda r:r['summed_duration_ns'],reverse=True),
                'memcpy_table_present':'CUPTI_ACTIVITY_KIND_MEMCPY' in tables,
                'limitations':['Copy bytes are logical transfer payload, NOT measured DRAM bytes.',
                    'Temporal overlap does not establish hidden cost or speedup; compare unprofiled A/B.',
                    'Uncovered interval is not proof of CPU overhead: memset, other activity, and synchronization may contribute.',
                    'Copy-kernel fallbacks appear in kernel time, not copy-engine events. No Tensor Core utilization inferred.'],
                'schema_reference':NSYS_DOC}
    finally: con.close()


def supplemental_metrics(text):
    header=None; output=[]
    for cells in csv.reader(io.StringIO(text)):
        if {'ID','Metric Name','Metric Unit','Metric Value'}<=set(cells): header=cells; continue
        if header and len(cells)==len(header):
            row=dict(zip(header,cells))
            if row.get('Metric Name') in OPTIONAL_METRICS:
                output.append({k:row[k] for k in header if k in ('ID','Kernel Name','Metric Name','Metric Unit','Metric Value','Process ID','Device','Context','Stream')})
    return output


def _write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def collect(args):
    prefix=Path(args.output_prefix).resolve(); prefix.parent.mkdir(parents=True,exist_ok=True)
    report={'schema_version':SCHEMA,'status':'starting','tool':args.tool,'traffic_measured':False}
    manifest=Path(str(prefix)+'.json')
    try:
        frozen=resolve_row(args.benchmark_report,args.variant,args.phase,args.length,args.batch_size,allow_diagnostic=args.allow_diagnostic)
        report['benchmark_selection']=frozen
        executable=shutil.which(args.tool)
        if not executable:
            report.update(status='unavailable',reason=args.tool+' not installed/on PATH; nothing installed')
            _write(manifest,report); return 2
        run_id=uuid.uuid4().hex; range_name=RANGE_PREFIX+'_'+run_id
        profile_path=str(prefix)+'.profile.json'
        if any(Path(str(prefix)+s).exists() for s in ('.sqlite','.nsys-rep','.ncu-rep','.csv','.profile.json')):
            raise TrafficError('Output files already exist; choose a new prefix to prevent stale report mixing')
        profiler=[sys.executable,'-m','shared_gdn_cuda.torch.profile_cache','--benchmark-report',str(Path(args.benchmark_report).resolve()),
                  '--variant',args.variant,'--phase',args.phase,'--length',str(args.length),'--batch-size',str(args.batch_size),
                  '--run-id',run_id,'--report',profile_path,'--warmup',str(args.warmup)]
        if args.allow_diagnostic: profiler.append('--allow-diagnostic')
        report.update(run_id=run_id,nvtx_range=range_name)
        def run(argv,label):
            result=subprocess.run(argv,capture_output=True,text=True,timeout=args.timeout)
            log=Path(str(prefix)+'.'+label+'.log'); log.write_text(result.stdout+'\n'+result.stderr)
            report.setdefault('commands',[]).append({'argv':argv,'exit_code':result.returncode,'log':str(log)})
            if result.returncode: raise TrafficError(label+' failed: see '+str(log))
            return result.stdout+'\n'+result.stderr
        report['tool_version']=run([executable,'--version'],'version')
        if args.tool=='nsys':
            run([executable,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--output',str(prefix),*profiler],'capture')
            run([executable,'export','--type=sqlite','--output',str(prefix)+'.sqlite',str(prefix)+'.nsys-rep'],'export')
        else:
            query=run([executable,'--query-metrics','--query-metrics-mode','all'],'metrics')
            metrics=discover_metrics(query)
            available=set(re.findall(r'[A-Za-z][A-Za-z0-9_]*__[A-Za-z0-9_.]+',query))
            optional=[m for m in OPTIONAL_METRICS if m in available]
            report.update(optional_metrics_available=optional,optional_metrics_unavailable=[m for m in OPTIONAL_METRICS if m not in available])
            run([executable,'--config-file','off','--target-processes','application-only','--cache-control','none','--clock-control','none',
                 '--replay-mode','application','--app-replay-mode','strict','--nvtx','--nvtx-push-pop-scope','process',
                 '--nvtx-include',range_name+'/', '--metrics',','.join(metrics+optional),'--csv','--page','raw','--print-units','base',
                 '--log-file',str(prefix)+'.csv','--export',str(prefix)+'.ncu-rep',*profiler],'capture')
        profile=json.loads(Path(profile_path).read_text())
        if (profile.get('status')!='completed' or profile.get('gpu_executed') is not True or
            profile.get('run_id')!=run_id or profile.get('steady_samples')!=1 or
            profile.get('benchmark_selection')!=frozen):
            raise TrafficError('Profiler did not complete the exact benchmark selection and single unique scope')
        files={'profile':profile_path}
        if args.tool=='nsys':
            device=frozen['arguments'].get('device','cuda:0'); device_id=int(device.split(':')[1]) if ':' in device else 0
            files['sqlite']=str(prefix)+'.sqlite'; files['raw']=str(prefix)+'.nsys-rep'
            measured=timeline_sqlite(files['sqlite'],range_name,device_id)
        else:
            files['csv']=str(prefix)+'.csv'; files['raw']=str(prefix)+'.ncu-rep'
            csv_text=Path(files['csv']).read_text(); measured=parse_ncu_csv(csv_text)
            measured.update(scope_verified=True,nvtx_range=range_name,optional_per_kernel_metrics=supplemental_metrics(csv_text))
        if sha(args.benchmark_report)!=frozen['benchmark_sha256'] or source_identity()!=frozen['source_identity']:
            raise TrafficError('Benchmark or sources changed during collection')
        report.update(status='completed',traffic_measured=True,measurement=measured,profile=profile,files=files,
                      sha256={key:sha(path) for key,path in files.items()},
                      unprofiled_speed_memory={k:v for k,v in frozen['row'].items() if k in (
                        'host_ms_median','event_ms_median','peak_torch_allocated_bytes','incremental_torch_peak_bytes','baseline_torch_allocated_bytes')})
        _write(manifest,report); return 0
    except Exception as error:
        report.update(status='failed',reason=str(error)); _write(manifest,report); return 1


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collect',help='collect one measured native row without retuning')
    c.add_argument('--benchmark-report',type=Path,required=True); c.add_argument('--variant',default='native_window_autotuned')
    c.add_argument('--phase',choices=('prefill','backward','forward_backward','decode'),default='forward_backward')
    c.add_argument('--length',type=int,default=8192); c.add_argument('--batch-size',type=int,default=1)
    c.add_argument('--output-prefix',type=Path,required=True); c.add_argument('--tool',choices=('nsys','ncu'),required=True)
    c.add_argument('--warmup',type=int,default=3); c.add_argument('--timeout',type=int,default=3600)
    c.add_argument('--allow-diagnostic',action='store_true')
    imp=sub.add_parser('inspect-sqlite',help='analyze a manually exported unique range (no benchmark provenance claim)')
    imp.add_argument('--sqlite',type=Path,required=True); imp.add_argument('--range',required=True)
    imp.add_argument('--device-id',type=int,default=0); imp.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='collect':
        if min(args.length,args.batch_size,args.warmup,args.timeout)<1: parser.error('sizes/warmup/timeout must be positive')
        return collect(args)
    try:
        result=timeline_sqlite(args.sqlite,args.range,args.device_id)
        _write(args.report,{'status':'completed','benchmark_provenance_verified':False,'measurement':result}); return 0
    except Exception as error:
        _write(args.report,{'status':'failed','reason':str(error)}); return 1


if __name__=='__main__': raise SystemExit(main())
