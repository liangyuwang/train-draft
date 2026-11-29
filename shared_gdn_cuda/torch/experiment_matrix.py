"""Plan or run staged GDN size/IO experiments using existing local packages only.

Default action is plan: no torch import, GPU allocation, build or installation.
Each run case is an isolated benchmark subprocess. A passing capacity lower
bound is not a fit guarantee. Failed/skipped/diagnostic cases remain visible.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from shared_gdn.core import Config
from .fla_reference import parameter_count, state_size

SCHEMA = 2
ROOT = Path(__file__).resolve().parents[2]
PAIRED = ('native_window_autotuned', 'native_window_autotuned_overlap')
CACHE = ('native_window_autotuned', 'native_window_autotuned_policy', 'native_window_autotuned_prewarm')
TENSOR = ('native_window_wy_core_reference', 'native_window_wy_local_bf16',
          'native_window_wy_grad_bf16', 'native_window_wy_boundary_bf16',
          'native_window_wy_core_bf16', 'native_window_wy_all_bf16')
FIXED = ('native_window_fixed_bf16', 'native_window_fixed_bf16_overlap')
WARPS = ('native_window_fixed_bf16', 'native_window_fixed_bf16_warp4')
QUALIFIED = ('accuracy_qualified','fla_comparable_qualified','fla_distribution_qualified')
PHASES = ('prefill', 'backward', 'forward_backward', 'decode')
ACTIVATION_IO_FIELDS = ('hidden_checkpoint_calls','hidden_checkpoint_payload_bytes',
    'hidden_prefetch_calls','hidden_prefetch_payload_bytes','direct_final_calls',
    'direct_final_payload_bytes','initial_hidden_copy_payload_bytes','state_checkpoint_payload_bytes')
MODELS = {'regression': (128,2,64,96), 'd512': (512,4,128,128),
          'd1024': (1024,8,128,128), 'd2048': (2048,16,128,128),
          'd4096': (4096,32,128,128), 'heads64': (1024,16,64,64)}
PRESETS = ('smoke','primary','geometry','context','cache','precision','tensor','pressure','fixed','warps')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def source_identity():
    paths=[]
    for directory in ('shared_gdn','shared_gdn_cuda'):
        paths.extend(p for p in (ROOT/directory).rglob('*')
                     if p.is_file() and p.suffix in ('.py','.cpp','.cu','.cuh','.hpp','.h')
                     and not any(part in ('build','__pycache__') for part in p.relative_to(ROOT).parts))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    return {'sha256':hashes,'combined_sha256':digest(hashes)}


def case(model, *, batch=1, length=8192, window=2048, loops=4, stride=1, dtype='bfloat16', variants=PAIRED, role='primary'):
    d,h,k,v=MODELS[model]
    return {'model':model,'configuration':asdict(Config(d,h,k,v,loops,4)),
            'batch_size':batch,'length':length,'window_size':window,'state_stride':stride,
            'dtype':dtype,'variants':list(variants),'role':role}


def preset_cases(name):
    if name=='smoke':
        return [case('regression',length=512,window=256,loops=l,role='smoke') for l in (1,4)]
    if name=='primary':
        return [case(m,batch=b,loops=l,role='small_model_control' if m=='regression' else 'primary')
                for b in (1,8) for m in ('regression','d512','d1024','d2048') for l in (1,4,16)]
    if name=='fixed':
        return [case(m,batch=b,loops=l,variants=FIXED,role='fixed_bf16_overlap')
                for b in (1,8) for m in ('d512','d1024','d2048') for l in (1,4,16)]
    if name=='warps':
        return [case(m,batch=b,length=n,variants=WARPS,role='fixed_bf16_warp_objective')
                for b in (1,8) for m in ('regression','d1024') for n in (2048,8192)]
    if name=='geometry':
        return [case(m,batch=b,loops=l,role='fixed_hidden_head_geometry')
                for b in (1,8) for m in ('d1024','heads64') for l in (1,4,16)]
    if name=='context':
        return [case('d1024',length=n,window=w,stride=s,role=role) for n,w,s,role in (
            (8192,2048,1,'context_anchor'),(2048,2048,1,'single_window_control'),
            (32768,2048,1,'long_context'),(8192,512,1,'window_size'),
            (8192,8192,1,'single_window_control'),(8192,2048,2,'state_checkpoint_stride'),
            (8192,2048,4,'state_checkpoint_stride'))]
    if name=='cache':
        return [case(m,loops=l,variants=CACHE,role='fixed_plan_weight_cache')
                for m in ('regression','d1024','d2048','d4096') for l in (1,4,16)]
    if name=='precision':
        return [case(m,dtype=d,role='storage_precision_control') for m in ('regression','d1024')
                for d in ('bfloat16','float32')]
    if name=='tensor':
        return [case(m,variants=TENSOR,role='fixed_geometry_tensor_core_ablation')
                for m in ('regression','d1024','d2048')]
    if name=='pressure':
        return [case('d4096',batch=b,loops=l,role='optional_capacity_pressure') for b in (1,8) for l in (1,4,16)]
    raise ValueError('unknown preset: '+name)


def capacity(spec, phases):
    cfg=Config(**spec['configuration']); b=spec['batch_size']; n=spec['length']
    p=parameter_count(cfg); s=state_size(cfg); width=2 if spec['dtype']=='bfloat16' else 4
    windows=(n+spec['window_size']-1)//spec['window_size']
    checks=(windows+spec['state_stride']-1)//spec['state_stride']
    training=any(phase in ('backward','forward_backward') for phase in phases)
    hidden=b*n*cfg.dim*width; states=cfg.loops*b*s*4
    components={'bf16_or_fp32_weight_bytes':p*width,'fp32_parameter_gradient_bytes':p*4 if training else 0,
                'one_hidden_bytes':hidden,'hidden_tape_bytes':(cfg.loops+1)*hidden if training else 0,
                'initial_state_bytes':states,'state_checkpoint_bytes':cfg.loops*checks*b*s*4 if training else 0,
                'one_sample_recurrent_state_bytes':cfg.heads*cfg.key_dim*cfg.value_dim*4,
                'one_sample_conv_cache_bytes':(s-cfg.heads*cfg.key_dim*cfg.value_dim)*4}
    native_floor=sum(components[key] for key in ('bf16_or_fp32_weight_bytes','fp32_parameter_gradient_bytes',
        'one_hidden_bytes','hidden_tape_bytes','initial_state_bytes','state_checkpoint_bytes'))
    # Existing benchmark validates native with a FP64 recurrent oracle, one
    # sample at a time for B>1. This excludes workspace and retained snapshots.
    oracle_input=n*cfg.dim*8
    oracle_checks=((n+63)//64+spec['state_stride']-1)//spec['state_stride']
    oracle_floor=p*8+oracle_input+cfg.loops*s*8
    if training:
        oracle_floor+=p*8+(cfg.loops+1)*oracle_input+cfg.loops*oracle_checks*s*8
    return {'parameter_count':p,'window_count':windows,'training':training,'components':components,
            'native_live_lower_bound_bytes':native_floor,'fp64_oracle_live_lower_bound_bytes':oracle_floor,
            'precheck_lower_bound_bytes':max(native_floor,oracle_floor),
            'not_included':['native/FLA/autotune workspaces','additional clones/cotangents/snapshots',
                            'CUDA-library allocations','allocator fragmentation'],
            'interpretation':'Capacity lower bounds only; not peak measurements, DRAM traffic, or a fit guarantee.'}


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',choices=('plan','run','collect'),default='plan')
    p.add_argument('--preset',choices=PRESETS,nargs='+',default=['primary'])
    p.add_argument('--output-dir',type=Path,default=Path('reports/experiment_matrix'))
    p.add_argument('--phases',choices=PHASES,nargs='+',default=list(PHASES))
    p.add_argument('--variants',nargs='+',default=None,help='explicit override; FLA is always the benchmark baseline')
    p.add_argument('--case-id',nargs='+',default=None,help='run/plan only listed stable case IDs')
    p.add_argument('--max-cases',type=int,default=None,help='explicit bounded prefix, recorded in manifest')
    p.add_argument('--warmup',type=int,default=3); p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--decode-steps',type=int,default=16)
    p.add_argument('--autotune-max-candidates',type=int,default=56)
    p.add_argument('--autotune-warmup',type=int,default=3); p.add_argument('--autotune-repeats',type=int,default=7)
    p.add_argument('--accuracy-policy',choices=('strict','fla_comparable','fla_distribution'),default='strict')
    p.add_argument('--diagnostic-timing',action='store_true',help='explicit finite-failure profiling; never qualifies failed accuracy')
    p.add_argument('--device',default='cuda:0'); p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--timeout-seconds',type=float,default=7200)
    p.add_argument('--capacity-fraction',type=float,default=.85)
    p.add_argument('--capacity-limit-gib',type=float,default=None,help='optional tighter cap for lower-bound precheck')
    p.add_argument('--resume',action='store_true',help='reuse only exact-identity complete reports, recheck file hash')
    p.add_argument('--profile-phases',choices=PHASES,nargs='+',default=None,help='collect requires an explicit measured phase selection')
    p.add_argument('--profile-tools',choices=('nsys','ncu'),nargs='+',default=None,help='collect requires explicit profiler tools')
    p.add_argument('--profile-variants',nargs='+',default=None,help='default: FLA and every native variant in selected cases')
    p.add_argument('--max-profile-jobs',type=int,default=12,help='explicit job-count ceiling; narrow selection or raise deliberately')
    p.add_argument('--allow-diagnostic-profile',action='store_true',help='profile measured accuracy failures without qualifying them')
    args=p.parse_args(argv)
    if (args.warmup<0 or args.repeats<1 or args.decode_steps<1 or args.autotune_max_candidates<2
            or args.autotune_warmup<0 or args.autotune_repeats<1 or (args.max_cases is not None and args.max_cases<1)):
        p.error('invalid repeat, warmup, candidate or max-cases count')
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds<=0: p.error('timeout must be finite and positive')
    if not math.isfinite(args.capacity_fraction) or not 0<args.capacity_fraction<=1: p.error('capacity-fraction must be in (0,1]')
    if args.capacity_limit_gib is not None and (not math.isfinite(args.capacity_limit_gib) or args.capacity_limit_gib<=0):
        p.error('capacity-limit-gib must be finite and positive')
    if args.max_profile_jobs<1: p.error('max-profile-jobs must be positive')
    if args.action=='collect' and not (args.case_id and args.profile_phases and args.profile_tools):
        p.error('collect requires --case-id, --profile-phases and --profile-tools; no implicit full sweep')
    for name in ('preset','phases','variants','case_id','profile_phases','profile_tools','profile_variants'):
        value=getattr(args,name)
        if value is not None and len(value)!=len(set(value)): p.error('duplicate '+name)
    return args


def benchmark_command(args, spec, report):
    c=spec['configuration']
    command=[args.python,'-m','shared_gdn_cuda.torch.benchmark','--report',str(report),
             '--dim',str(c['dim']),'--heads',str(c['heads']),'--key-dim',str(c['key_dim']),
             '--value-dim',str(c['value_dim']),'--loops',str(c['loops']),'--conv-size',str(c['conv_size']),
             '--batch-sizes',str(spec['batch_size']),'--lengths',str(spec['length']),
             '--window-size',str(spec['window_size']),'--state-stride',str(spec['state_stride']),
             '--chunk-size','64','--fla-chunk-size','64','--dtype',spec['dtype'],
             '--matmul-precision','auto','--accuracy-policy',args.accuracy_policy,
             '--warmup',str(args.warmup),'--repeats',str(args.repeats),'--decode-steps',str(args.decode_steps),
             '--autotune-max-candidates',str(args.autotune_max_candidates),
             '--autotune-warmup',str(args.autotune_warmup),'--autotune-repeats',str(args.autotune_repeats),
             '--seed',str(args.seed),'--device',args.device,'--autotune-fixed-window',
             '--phases',*args.phases,'--variants',*spec['variants']]
    if args.diagnostic_timing: command.append('--diagnostic-timing')
    return command


def same_fla_controls(args):
    """Separately executable controls, never counted as native runner results."""
    controls=[]
    for model in ('d1024','d2048'):
        d,h,k,v=MODELS[model]
        report=args.output_dir.resolve()/('same_fla_'+model+'.json')
        controls.append({'model':model,'status':'not_run_by_native_matrix',
            'contract':'Same official FLA BF16 core and FP32 shell dW in all three schedules; none/module checkpoints. Extra FP32 master is explicit; not the native implementation.',
            'command':[args.python,'-m','shared_gdn_cuda.torch.benchmark_fla_schedule',
                '--dim',str(d),'--heads',str(h),'--key-dim',str(k),'--value-dim',str(v),
                '--loops','1','4','16','--batch-sizes','1','--lengths','8192','--window-sizes','2048',
                '--checkpoint-modes','none','module','--gradient-policy','fp32',
                '--warmup',str(args.warmup),'--repeats',str(args.repeats),
                '--seed',str(args.seed),'--device',args.device,'--report',str(report)],
            'counter_command':[args.python,'-m','shared_gdn_cuda.torch.fla_schedule_traffic','collect-sweep',
                '--benchmark-report',str(report),'--output-dir',str(report.with_suffix(''))+'_traffic','--require-primary']})
    return controls


def build_plan(args):
    entries=[]; seen=set()
    for preset in args.preset:
        for spec in preset_cases(preset):
            if args.variants: spec['variants']=list(args.variants)
            key=digest({k:v for k,v in spec.items() if k!='role'})
            if key in seen: continue
            seen.add(key)
            c=spec['configuration']
            name='D%d_H%d_K%d_V%d_B%d_N%d_W%d_L%d_S%d_%s_%s' % (
                c['dim'],c['heads'],c['key_dim'],c['value_dim'],spec['batch_size'],spec['length'],
                spec['window_size'],c['loops'],spec['state_stride'],spec['dtype'],key[:8])
            entries.append({'case_id':name,'preset':preset,'spec':spec,'capacity':capacity(spec,args.phases)})
    requested=len(entries)
    if args.case_id:
        unknown=set(args.case_id)-{row['case_id'] for row in entries}
        if unknown: raise ValueError('case IDs outside selected presets: '+', '.join(sorted(unknown)))
        entries=[row for row in entries if row['case_id'] in args.case_id]
    if args.max_cases: entries=entries[:args.max_cases]
    settings={k:v for k,v in vars(args).items() if k not in ('action','resume','output_dir')}
    source=source_identity()
    for entry in entries:
        entry['command']=benchmark_command(args,entry['spec'],Path('CASE_DIR/benchmark.json'))
        entry['identity']=digest({'spec':entry['spec'],'command':entry['command'],'source':source['combined_sha256'],
                                  'pythonpath':os.environ.get('PYTHONPATH'),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')})
        entry['status']='planned'
    return {'schema_version':SCHEMA,'experiment':'gdn_size_io_matrix','status':'planned','settings':settings,
            'source':source,'cases':entries,'selected_cases':len(entries),'preset_cases_before_filters':requested,
            'same_fla_controls':same_fla_controls(args),
            'contract':{'packages_installed':False,'default_action':'plan_only_no_gpu',
                'accuracy':'Existing benchmark budgets unchanged; explicit policy recorded, no auto tolerance inflation.',
                'pairing':'Autotuned presets calibrate once; fixed/warps presets never tune. Matched siblings change only the named switch.',
                'timing':'Uninstrumented benchmark only; Nsight capture is a separate command.',
                'fla':'Same input/weights; native recomputation vs ordinary FLA autograd remains an explicit algorithmic difference.',
                'small_model':'D128 has a different K/V ratio and is a regression control, not a pure-width scaling datapoint.'}}


PROBE = r'''
import importlib.util,json,sys
try:
    missing=[name for name in ('torch','fla','shared_gdn_cuda._C') if importlib.util.find_spec(name) is None]
    if missing:
        print(json.dumps({'status':'unavailable','missing':missing}));sys.exit(2)
    import torch
    if not torch.cuda.is_available():
        print(json.dumps({'status':'unavailable','reason':'CUDA unavailable'}));sys.exit(2)
    device=torch.device(sys.argv[1]); torch.cuda.set_device(device)
    props=torch.cuda.get_device_properties(device);free,total=torch.cuda.mem_get_info(device)
    from pathlib import Path
    import hashlib
    from shared_gdn_cuda.torch.fla_reference import fla_metadata
    from shared_gdn_cuda.torch.module import load_extension
    extension=load_extension(); binary=Path(extension.__file__)
    provenance={'fla':fla_metadata('bfloat16'),'extension_file':str(binary),
                'extension_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
                'binding_api_version':extension.binding_api_version()}
    print(json.dumps({'status':'available','torch':torch.__version__,'cuda_runtime':torch.version.cuda,
      'device':str(device),'name':props.name,'uuid':str(getattr(props,'uuid','unknown')),'provenance':provenance,
      'capability':[props.major,props.minor],'total_bytes':total,'free_bytes':free,
      'multiprocessors':props.multi_processor_count,'l2_cache_bytes':getattr(props,'L2_cache_size',None)}))
except Exception as e:
    print(json.dumps({'status':'failed','reason':str(e)}));sys.exit(1)
'''


def probe_runtime(args):
    try:
        result=subprocess.run([args.python,'-c',PROBE,args.device],cwd=ROOT,text=True,capture_output=True,
                              timeout=min(args.timeout_seconds,60),env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        value=json.loads(result.stdout.strip().splitlines()[-1])
        value['exit_code']=result.returncode
        return value
    except Exception as error:
        return {'status':'failed','reason':'runtime probe: '+str(error)}


def runtime_identity(runtime):
    return digest({k:v for k,v in runtime.items() if k not in ('free_bytes','exit_code')})


def validate_report(report, spec, phases):
    expected={(name,phase,spec['batch_size'],spec['length']) for name in ['fla',*spec['variants']] for phase in phases}
    rows=report.get('results',[])
    keys=[(r.get('variant'),r.get('phase'),r.get('batch_size'),r.get('length')) for r in rows]
    configuration_matches=report.get('configuration')==spec['configuration'] and report.get('dtype')==spec['dtype']
    complete=configuration_matches and len(keys)==len(set(keys)) and set(keys)==expected
    finite=complete and all(all(isinstance(r.get(k),(float,int)) and math.isfinite(r[k]) and r[k]>0
                                for k in ('host_ms_median','event_ms_median')) for r in rows)
    counter_errors=[]
    for row in rows:
        if row.get('variant') not in spec['variants']: continue
        stats=row.get('session_stats') or {}
        missing=[key for key in ACTIVATION_IO_FIELDS if type(stats.get(key)) is not int or stats[key]<0]
        if type(stats.get('activation_io_schema')) is not int or stats.get('activation_io_schema')!=1:
            missing.insert(0,'activation_io_schema=1')
        if missing:
            counter_errors.append({'variant':row.get('variant'),'phase':row.get('phase'),'missing_or_invalid':missing})
    counters_valid=not counter_errors
    checks=[]
    for base,variant,knob,off,on in (
            ('native_window_autotuned','native_window_autotuned_overlap','overlap',False,True),
            ('native_window_autotuned','native_window_autotuned_policy','cache_weights',False,True),
            ('native_window_autotuned','native_window_autotuned_prewarm','prewarm_weights',False,True),
            ('native_window_fixed_bf16','native_window_fixed_bf16_overlap','overlap',False,True),
            ('native_window_fixed_bf16','native_window_fixed_bf16_warp4','wy_tensor_warps',2,4)):

        if variant not in spec['variants']: continue
        for phase in phases:
            left=next((r for r in rows if r.get('variant')==base and r.get('phase')==phase),None)
            right=next((r for r in rows if r.get('variant')==variant and r.get('phase')==phase),None)
            if left is None or right is None:
                checks.append({'variant':variant,'phase':phase,'passed':False,'reason':'missing pair'});continue
            lo,ro=left.get('native_options') or {},right.get('native_options') or {}
            differences=sorted(k for k in lo.keys()|ro.keys() if lo.get(k)!=ro.get(k))
            checks.append({'variant':variant,'phase':phase,'control':base,'changed_option':knob,'passed':differences==[knob] and lo.get(knob)==off
                           and ro.get(knob)==on and left.get('native_schedule')==right.get('native_schedule'),
                           'different_options':differences})
    controls=all(c['passed'] for c in checks)
    terminal=report.get('status') in ('passed','passed_with_fla_mismatch','fla_comparable_passed','fla_distribution_passed')
    qualified=finite and controls and counters_valid and terminal and all(r.get('timing_classification') in
                   QUALIFIED for r in rows)
    return {'measurement_complete':finite,'configuration_matches':configuration_matches,'paired_controls_valid':controls,'paired_checks':checks,
            'accuracy_qualified':qualified,'child_status':report.get('status'),
            'activation_io_contract_passed':counters_valid,'activation_io_errors':counter_errors,
            'rebuild_reason':None if counters_valid else 'Rebuild the native CUDA extension: activation_io_schema=1 and all new activation IO payload/call counters are required; ABI 10 alone does not establish this implementation.',
            'missing_rows':[list(k) for k in sorted(expected-set(keys))],
            'unexpected_or_duplicate_rows':len(keys)!=len(set(keys)) or bool(set(keys)-expected)}


def profiling_commands(args, spec, report_path, report):
    commands=[]
    for row in report.get('results',[]):
        if row.get('variant') not in ['fla',*spec['variants']]: continue
        for tool in ('nsys','ncu'):
            prefix=report_path.parent/('profile_'+row['variant']+'_'+row['phase']+'_'+tool)
            commands.append({'variant':row['variant'],'phase':row['phase'],'tool':tool,
                'requires_allow_diagnostic':row.get('timing_classification') not in QUALIFIED,
                'command':[args.python,'-m','shared_gdn_cuda.torch.native_traffic','collect',
                    '--benchmark-report',str(report_path),'--variant',row['variant'],'--phase',row['phase'],
                    '--length',str(spec['length']),'--batch-size',str(spec['batch_size']),
                    '--output-prefix',str(prefix),'--tool',tool]+(['--allow-diagnostic'] if args.diagnostic_timing else [])})
    return commands


def resumable(previous, entry, runtime):
    if previous.get('identity')!=entry['identity'] or previous.get('runtime_identity')!=runtime_identity(runtime): return False
    if previous.get('status') not in ('measured','measured_diagnostic'): return False
    path=Path(previous.get('benchmark_report',''))
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==previous.get('benchmark_report_sha256')


def run_case(args, entry, directory, runtime):
    entry=dict(entry); entry['runtime_identity']=runtime_identity(runtime)
    lower=entry['capacity']['precheck_lower_bound_bytes']
    limit=int(runtime['free_bytes']*args.capacity_fraction)
    if args.capacity_limit_gib is not None: limit=min(limit,int(args.capacity_limit_gib*2**30))
    entry['capacity_check']={'lower_bound_bytes':lower,'allowed_bytes':limit,'runtime_free_bytes':runtime['free_bytes'],
                             'fit_not_guaranteed':True}
    if lower>limit:
        entry.update(status='skipped_capacity',reason='Known live allocation lower bound exceeds configured available capacity; shape was not changed.')
        return entry
    directory.mkdir(parents=True,exist_ok=True)
    index=1
    while (directory/('attempt-%03d'%index)).exists(): index+=1
    attempt=directory/('attempt-%03d'%index);attempt.mkdir()
    report_path=attempt/'benchmark.json'; log_path=attempt/'benchmark.log'
    command=benchmark_command(args,entry['spec'],report_path)
    entry.update(status='running',command=command,benchmark_report=str(report_path),log=str(log_path))
    began=time.monotonic()
    try:
        with log_path.open('w') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout_seconds,
                                  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        entry['exit_code']=result.returncode
    except subprocess.TimeoutExpired:
        entry.update(status='timeout',reason='Benchmark exceeded explicit timeout; no partial measurement qualified.')
        return entry
    except OSError as error:
        entry.update(status='failed',reason=str(error));return entry
    finally: entry['elapsed_seconds']=time.monotonic()-began
    try:
        report=json.loads(report_path.read_text())
    except (OSError,ValueError) as error:
        entry.update(status='failed',reason='Missing or malformed benchmark report: '+str(error));return entry
    entry['benchmark_report_sha256']=hashlib.sha256(report_path.read_bytes()).hexdigest()
    validation=validate_report(report,entry['spec'],args.phases);entry['validation']=validation
    entry['environment']=report.get('environment'); entry['autotuning']=report.get('autotuning')
    entry['source_identity']=report.get('source_identity'); entry['results']=report.get('results',[])
    entry['native_ablations']=report.get('native_ablations',[])
    entry['batch_scaling']=report.get('batch_scaling',[])
    entry['fixed_plan_phase_comparisons']=fixed_phase_comparisons(report)
    entry['profiling_todo']=profiling_commands(args,entry['spec'],report_path,report)
    error=str(report.get('error',''))+' '+str(report.get('reason',''))
    if result.returncode==2 or report.get('status')=='unavailable': status='unavailable'
    elif 'out of memory' in error.lower(): status='oom'
    elif not validation['activation_io_contract_passed']:
        status='stale_extension';error=validation['rebuild_reason']
    elif validation['measurement_complete'] and validation['paired_controls_valid']:
        status='measured' if result.returncode==0 and validation['accuracy_qualified'] else 'measured_diagnostic'
    else: status='failed'
    entry.update(status=status,reason=error.strip() or None)
    return entry


def fixed_phase_comparisons(report):
    """Report fixed pair timings by actual phase, never infer a training winner from prefill."""
    rows=report.get('results',[]); comparisons=[]
    for candidate,knob in ((FIXED[1],'overlap'),(WARPS[1],'wy_tensor_warps')):
        for right in rows:
            if right.get('variant')!=candidate: continue
            match=lambda left: left.get('variant')==FIXED[0] and all(left.get(k)==right.get(k) for k in ('phase','batch_size','length','dtype'))
            controls=[left for left in rows if match(left)]
            if len(controls)!=1: continue
            left=controls[0];lo=left.get('native_options') or {};ro=right.get('native_options') or {}
            differences=sorted(k for k in lo.keys()|ro.keys() if lo.get(k)!=ro.get(k))
            matched=differences==[knob] and left.get('native_schedule')==right.get('native_schedule')
            lt,rt=left.get('host_ms_median'),right.get('host_ms_median')
            finite=all(isinstance(v,(float,int)) and math.isfinite(v) and v>0 for v in (lt,rt))
            qualified=matched and finite and all(r.get('timing_classification') in QUALIFIED and r.get('accuracy_passed',True) for r in (left,right))
            ratio=lt/rt if matched and finite else None
            comparisons.append({'control':FIXED[0],'candidate':candidate,'changed_option':knob,
                'phase':right['phase'],'objective':right['phase'],'batch_size':right['batch_size'],'length':right['length'],
                'same_other_options':matched,'different_options':differences,
                'raw_control_over_candidate':ratio,'accuracy_qualified':qualified,
                'qualified_speedup':ratio if qualified else None,
                'control_samples_host_ms':left.get('samples_host_ms',[]),'candidate_samples_host_ms':right.get('samples_host_ms',[]),
                'interpretation':'Independent phase result; forward_backward is the training objective. No autotune winner inferred from prefill.'})
    return comparisons


def profile_jobs(args, manifest):
    """Validate a bounded selection before launching any external profiler."""
    if manifest.get('schema_version')!=SCHEMA: raise ValueError('Matrix schema changed; rerun the benchmark matrix')
    if manifest.get('source')!=source_identity(): raise ValueError('Matrix sources differ; rerun benchmarks before profiling')
    entries={row['case_id']:row for row in manifest.get('cases',[])+manifest.get('previous_unselected_cases',[])}
    unknown=set(args.case_id)-set(entries)
    if unknown: raise ValueError('Unknown measured case IDs: '+', '.join(sorted(unknown)))
    jobs=[]
    for case_id in args.case_id:
        entry=entries[case_id]
        if entry.get('status') not in ('measured','measured_diagnostic'):
            raise ValueError(case_id+': no complete measurement available')
        path=Path(entry.get('benchmark_report',''))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry.get('benchmark_report_sha256'):
            raise ValueError(case_id+': benchmark file missing or changed')
        report=json.loads(path.read_text())
        validation=validate_report(report,entry['spec'],manifest['settings']['phases'])
        if not (validation['measurement_complete'] and validation['paired_controls_valid'] and validation['activation_io_contract_passed']):
            raise ValueError(case_id+': incomplete or confounded benchmark measurements')
        variants=args.profile_variants or ['fla',*entry['spec']['variants']]
        for phase in args.profile_phases:
            for variant in variants:
                matches=[r for r in report['results'] if r['variant']==variant and r['phase']==phase]
                if len(matches)!=1: raise ValueError(case_id+': measured row missing for '+variant+'/'+phase)
                row=matches[0]
                diagnostic=(row.get('timing_classification') not in QUALIFIED or row.get('accuracy_passed') is False
                            or (variant=='fla' and row.get('baseline_accuracy_passed') is False))
                if diagnostic and not args.allow_diagnostic_profile:
                    raise ValueError(case_id+': accuracy-failed row requires --allow-diagnostic-profile: '+variant+'/'+phase)
                for tool in args.profile_tools:
                    jobs.append({'case_id':case_id,'variant':variant,'phase':phase,'tool':tool,
                        'length':entry['spec']['length'],'batch_size':entry['spec']['batch_size'],
                        'benchmark_report':str(path.resolve()),'benchmark_sha256':entry['benchmark_report_sha256'],
                        'diagnostic':diagnostic,'unprofiled_speed_memory':{key:row.get(key) for key in
                            ('host_ms_median','event_ms_median','peak_torch_allocated_bytes','incremental_torch_peak_bytes')},
                        'status':'planned'})
    if len(jobs)>args.max_profile_jobs:
        raise ValueError('Selection has %d profiler jobs, exceeding --max-profile-jobs=%d; narrow the selection or raise the explicit ceiling' % (len(jobs),args.max_profile_jobs))
    if not jobs: raise ValueError('No profiler jobs selected')
    return jobs


def traffic_comparisons(jobs):
    """Keep hardware counters, timeline and uninstrumented speed in separate fields."""
    completed=[j for j in jobs if j.get('traffic_measured') is True]
    indexed={(j['case_id'],j['phase'],j['tool'],j['variant']):j for j in completed}
    comparisons=[]
    for right in completed:
        if right['variant']=='fla':continue
        controls=[('fla','implementation_comparison')]
        if right['variant'] in (FIXED[1],WARPS[1]):controls.append((FIXED[0],'fixed_plan_single_switch'))
        for control,kind in controls:
            left=indexed.get((right['case_id'],right['phase'],right['tool'],control))
            if left is None:continue
            fields=('dram_read_bytes','dram_write_bytes','l2_read_bytes','l2_write_bytes') if right['tool']=='ncu' else (
                'logical_d2d_bytes','kernel_union_ns','copy_union_ns','copy_compute_intersection_ns','d2d_time_overlapped_fraction')
            values={}
            for field in fields:
                a=(left.get('measurement') or {}).get(field);b=(right.get('measurement') or {}).get(field)
                if all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in (a,b)):
                    values[field]={'control':a,'candidate':b,'candidate_minus_control':b-a,
                                   'candidate_over_control':b/a if a else None}
            comparisons.append({'case_id':right['case_id'],'phase':right['phase'],'tool':right['tool'],
                'control':control,'candidate':right['variant'],'comparison_kind':kind,
                'accuracy_qualified':not (left['diagnostic'] or right['diagnostic']),
                'measurements':values,'control_unprofiled':left['unprofiled_speed_memory'],
                'candidate_unprofiled':right['unprofiled_speed_memory'],
                'interpretation':'NCU totals cover kernel counters only; NSYS D2D bytes are payload. Do not add them or use profile duration as normal latency.'})
    return comparisons


def collect_selected(args):
    output=args.output_dir.resolve();matrix_path=output/'matrix.json'
    try:
        manifest=json.loads(matrix_path.read_text()); jobs=profile_jobs(args,manifest)
    except (OSError,ValueError,KeyError) as error:
        print('Cannot collect: '+str(error),file=sys.stderr);return 1
    matrix_sha=hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    number=1
    while (output/'traffic'/('collection-%03d'%number)).exists(): number+=1
    directory=output/'traffic'/('collection-%03d'%number);directory.mkdir(parents=True)
    index=directory/'collection.json'
    collection={'schema_version':1,'status':'running','benchmark_matrix':str(matrix_path),
        'benchmark_matrix_sha256':matrix_sha,'selection':{'case_ids':args.case_id,'phases':args.profile_phases,
        'tools':args.profile_tools,'variants':args.profile_variants,'max_profile_jobs':args.max_profile_jobs,
        'allow_diagnostic':args.allow_diagnostic_profile},'jobs':jobs,
        'contract':'Measured selected rows only; counters and timeline do not replace unprofiled timings. Completion applies to this explicit selection, not the entire matrix.'}
    write_json(index,collection)
    for number,job in enumerate(jobs):
        prefix=directory/('job-%03d-%s-%s-%s'%(number,job['variant'],job['phase'],job['tool']))
        command=[args.python,'-m','shared_gdn_cuda.torch.native_traffic','collect',
            '--benchmark-report',job['benchmark_report'],'--variant',job['variant'],'--phase',job['phase'],
            '--length',str(job['length']),'--batch-size',str(job['batch_size']),
            '--tool',job['tool'],'--output-prefix',str(prefix),'--warmup',str(max(1,args.warmup)),
            '--timeout',str(max(1,int(args.timeout_seconds)))]
        if args.allow_diagnostic_profile: command.append('--allow-diagnostic')
        profile_path=Path(str(prefix)+'.json');log=Path(str(prefix)+'.driver.log')
        job.update(command=command,profile_report=str(profile_path),log=str(log),status='running')
        write_json(index,collection)
        try:
            if hashlib.sha256(matrix_path.read_bytes()).hexdigest()!=matrix_sha:
                raise ValueError('Matrix changed during collection')
            if source_identity()!=manifest['source']: raise ValueError('Sources changed during collection')
            with log.open('w') as handle:
                completed=subprocess.run(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                    timeout=args.timeout_seconds,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
            job['exit_code']=completed.returncode
            result=json.loads(profile_path.read_text())
            if completed.returncode==2 and result.get('status')=='unavailable':
                job.update(status='unavailable',reason=result.get('reason'))
            elif completed.returncode!=0 or result.get('status')!='completed' or result.get('traffic_measured') is not True:
                job.update(status='failed',reason=result.get('reason','Profiler did not complete a measured scope'))
            else:
                selection=result.get('benchmark_selection',{});row=selection.get('row',{})
                if selection.get('benchmark_sha256')!=job['benchmark_sha256'] or any(row.get(k)!=job[k] for k in ('variant','phase','length','batch_size')):
                    raise ValueError('Profiler result does not match selected benchmark row')
                artifacts=result.get('files',{});hashes=result.get('sha256',{})
                if not artifacts or set(artifacts)!=set(hashes): raise ValueError('Profiler artifact hashes missing')
                for key,path in artifacts.items():
                    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=hashes[key]:
                        raise ValueError('Profiler artifact changed: '+key)
                if hashlib.sha256(Path(job['benchmark_report']).read_bytes()).hexdigest()!=job['benchmark_sha256']:
                    raise ValueError('Benchmark changed during collection')
                if source_identity()!=manifest['source']: raise ValueError('Sources changed during collection')
                if hashlib.sha256(matrix_path.read_bytes()).hexdigest()!=matrix_sha: raise ValueError('Matrix changed during collection')
                job['diagnostic']=job['diagnostic'] or selection.get('accuracy_qualified') is False
                job.update(status='completed_diagnostic' if job['diagnostic'] else 'completed',
                    traffic_measured=True,profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
                    measurement=result.get('measurement'),artifacts=artifacts,artifact_sha256=hashes)
        except subprocess.TimeoutExpired:
            job.update(status='timeout',reason='Profiler exceeded explicit collection timeout')
        except (OSError,ValueError,KeyError) as error:
            job.update(status='failed',reason=str(error))
        write_json(index,collection)
    statuses=[job['status'] for job in jobs]
    complete=all(s in ('completed','completed_diagnostic') for s in statuses)
    collection['status']='completed_diagnostic' if complete and any(job['diagnostic'] for job in jobs) else 'completed' if complete else 'incomplete'
    collection['traffic_measured_jobs']=sum(job.get('traffic_measured') is True for job in jobs)
    collection['comparisons']=traffic_comparisons(jobs)
    write_json(index,collection)
    # Benchmark pass/fail is never changed by profiling, including diagnostic collection.
    if hashlib.sha256(matrix_path.read_bytes()).hexdigest()==matrix_sha:
        manifest.setdefault('traffic_collections',[]).append({'report':str(index),
            'sha256':hashlib.sha256(index.read_bytes()).hexdigest(),'status':collection['status'],
            'selected_jobs':len(jobs),'measured_jobs':collection['traffic_measured_jobs'],
            'selection':collection['selection']})
        manifest['traffic_status']='see explicit traffic_collections; unselected rows remain uncollected'
        write_json(matrix_path,manifest)
    print(json.dumps({'status':collection['status'],'report':str(index),'selected_jobs':len(jobs),
                      'measured_jobs':collection['traffic_measured_jobs']}))
    if complete:return 0
    return 2 if all(s=='unavailable' for s in statuses) else 1


def main(argv=None):
    args=parse_args(argv)
    if args.action=='collect': return collect_selected(args)
    try: manifest=build_plan(args)
    except ValueError as error: print(str(error),file=sys.stderr);return 1
    output=args.output_dir.resolve();path=output/'matrix.json'
    if args.action=='plan':
        write_json(output/'plan.json',manifest)
        print(json.dumps({'status':'planned','cases':len(manifest['cases']),'report':str(output/'plan.json'),
                          'gpu_executed':False,'largest_lower_bound_gib':max(r['capacity']['precheck_lower_bound_bytes'] for r in manifest['cases'])/2**30}))
        return 0
    previous={}
    if path.exists():
        if not args.resume:
            print('Existing matrix.json: use --resume or a new output-dir; no results overwritten.',file=sys.stderr);return 1
        try:
            document=json.loads(path.read_text())
            if document.get('schema_version')!=SCHEMA: raise ValueError('incompatible schema')
            previous={row['case_id']:row for row in document.get('previous_unselected_cases',[])+document['cases']}
        except (OSError,ValueError,KeyError) as error:
            print('Cannot resume: '+str(error),file=sys.stderr);return 1
    selected={row['case_id'] for row in manifest['cases']}
    manifest['previous_unselected_cases']=[row for key,row in previous.items() if key not in selected]
    runtime=probe_runtime(args);manifest['runtime']=runtime
    if runtime.get('status')!='available':
        manifest['status']='unavailable' if runtime.get('status')=='unavailable' else 'failed'
        for entry in manifest['cases']: entry['status']='not_run_'+manifest['status']
        write_json(path,manifest);print(json.dumps({'status':manifest['status'],'report':str(path),'runtime':runtime}))
        return 2 if manifest['status']=='unavailable' else 1
    manifest['status']='running';write_json(path,manifest)
    for i,entry in enumerate(manifest['cases']):
        old=previous.get(entry['case_id'],{})
        if args.resume and resumable(old,entry,runtime):
            entry=dict(old,resumed=True)
        else:
            current=probe_runtime(args)
            if source_identity()['combined_sha256']!=manifest['source']['combined_sha256']:
                entry=dict(entry,status='not_run_source_changed')
            elif current.get('status')!='available' or runtime_identity(current)!=runtime_identity(runtime):
                entry=dict(entry,status='not_run_runtime_changed',runtime=current)
            else:
                print('[%d/%d] %s'%(i+1,len(manifest['cases']),entry['case_id']),flush=True)
                entry=run_case(args,entry,output/'cases'/entry['case_id'],current)
        manifest['cases'][i]=entry;write_json(path,manifest)
        if entry['status']=='stale_extension':
            for pending in manifest['cases'][i+1:]:
                pending.update(status='not_run_stale_extension',reason=entry['reason'])
            break
    counts={status:sum(row['status']==status for row in manifest['cases']) for status in sorted({r['status'] for r in manifest['cases']})}
    manifest['status']='passed' if all(row['status']=='measured' for row in manifest['cases']) else 'incomplete'
    manifest['counts']=counts
    manifest['traffic_status']='not_collected; use each profiling_todo command (separate from latency timing)'
    write_json(path,manifest)
    print(json.dumps({'status':manifest['status'],'counts':counts,'report':str(path)}))
    return 0 if manifest['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
