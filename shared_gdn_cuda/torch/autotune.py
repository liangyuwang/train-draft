"""Explicit, bounded startup tuning for the full shared GDN module.

No JIT compilation or package installation. Existing CUDA variants are measured
on isolated tensors; training selects one immutable forward/recompute/backward
plan. Strict accuracy budgets are the existing benchmark defaults. Explicit
FLA-relative policies use actual official FLA references and retain the original
strict diagnostics; neither changes strict tolerances. All CUDA imports are lazy so policy tests run on the host.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

from .accuracy_metrics import (tensor_metrics, accuracy_policy_metadata, fla_comparable_results,
                               parameter_gradient_slices)

SCHEMA = 6
SCHEDULE_DEFAULTS = dict(chunk_size=64, window_size=2048, state_stride=1, batch_tile=0)
TUNABLE = frozenset(('recurrence', 'wy_precision', 'wy_chunk_size', 'wy_value_tile',
                     'wy_tensor_warps', 'parallel_param_grads', 'param_grad_rows',
                     'window_size', 'batch_tile', 'parallel_shell', 'state_stride',
                     'wy_tensor_backward', 'wy_tensor_boundary', 'wy_parallel_solve', 'wy_core_precision', 'overlap'))
_MEMORY_CACHE = {}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


class AutotuneError(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class TunedPlan:
    """Immutable options; accessing options/report returns independent copies."""
    key: str
    _options_json: str
    _spec_json: str
    _report_json: str

    @property
    def options(self):
        return json.loads(self._options_json)

    @property
    def report(self):
        return json.loads(self._report_json)

    def matches(self, x, params, cfg, initial=None, *, phase=None):
        spec = json.loads(self._spec_json)
        if phase is not None and phase != spec['phase']:
            return False
        if (list(x.shape) != spec['shape'] or str(x.dtype) != spec['dtype'] or
                str(x.device) != spec['device'] or list(x.stride()) != spec['stride'] or
                list(params.shape) != spec['parameter_shape'] or
                list(params.stride()) != spec['parameter_stride'] or
                str(params.dtype) != spec['dtype'] or params.device != x.device or
                asdict(cfg) != spec['configuration']):
            return False
        return initial is None or (list(initial.shape) == spec['cache_shape'] and
                                   str(initial.dtype) == spec['cache_dtype'] and initial.device == x.device and
                                   list(initial.stride()) == spec['cache_stride'])

    def run(self, x, params, cfg, initial=None, *, session=None):
        import torch
        from .module import native_forward
        training = torch.is_grad_enabled() and any(t.requires_grad for t in (x, params, initial) if t is not None)
        phase = 'training' if training else json.loads(self._spec_json)['phase']
        if not training and phase == 'training':
            raise ValueError('training plan requires an enabled gradient path; retune for inference')
        if not self.matches(x, params, cfg, initial, phase=phase):
            raise ValueError('input/configuration/phase differs from the tuned plan; explicitly retune this workload')
        return native_forward(x, params, cfg, initial=initial, session=session, **self.options)


def _dtype_name(dtype):
    """Normalize torch dtype objects and public names; never guess FP32."""
    name = str(dtype).lower()
    aliases = {'bfloat16': 'torch.bfloat16', 'bf16': 'torch.bfloat16',
               'float32': 'torch.float32', 'fp32': 'torch.float32',
               'float64': 'torch.float64', 'fp64': 'torch.float64', 'double': 'torch.float64'}
    name = aliases.get(name, name)
    if name not in ('torch.bfloat16', 'torch.float32', 'torch.float64'):
        raise ValueError('unsupported autotune accuracy dtype: '+str(dtype))
    return name


def _budgets(dtype):
    # These are the existing benchmark defaults. Storage dtype controls the
    # contract, not FP32 state dtype, oracle dtype, or requested WY dot precision.
    mixed = _dtype_name(dtype) == 'torch.bfloat16'
    return {'forward': {'atol': .02 if mixed else 5e-4, 'rtol': .05 if mixed else 3e-3},
            'gradient': {'atol': .03 if mixed else 2e-3, 'rtol': .1 if mixed else 5e-3}}


def _canonical(options, phase, tokens):
    result = dict(options)
    result.setdefault('wy_core_precision', 'bf16x6')
    if phase == 'decode' or tokens == 1:
        result.update(recurrence='recurrent', wy_precision='fp32', wy_tensor_warps=1,
                      wy_value_tile=0, wy_chunk_size=32, window_size=1, parallel_param_grads=False,
                      param_grad_rows=256, parallel_shell=False, wy_tensor_backward=False,
                      wy_tensor_boundary=False, wy_parallel_solve=False)
    elif result['recurrence'] == 'recurrent':
        result.update(wy_precision='fp32', wy_tensor_warps=1, wy_value_tile=0, wy_chunk_size=32,
                      wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False)
    if phase != 'training':
        result.update(parallel_param_grads=False, param_grad_rows=256, wy_tensor_backward=False, wy_parallel_solve=False)
    if result.get('wy_tensor_boundary', False):
        result['wy_parallel_solve'] = False  # fused boundary has its own cooperative solve
        result['wy_value_tile'] = 0  # unused SIMT tile must not consume duplicate trials
    if result['wy_precision'] == 'fp32' and not (result.get('wy_tensor_backward', False) or result.get('wy_tensor_boundary', False)):
        result['wy_tensor_warps'] = 1
    if not (result.get('wy_tensor_backward') or result.get('wy_tensor_boundary')):
        result['wy_core_precision'] = 'bf16x6'
    if not result['parallel_param_grads']:
        result['param_grad_rows'] = 256
    return result


def _batch_choices(base, batch):
    cap = min(batch, base.get('batch_tile', 0) or batch)
    return sorted({1, min(4, cap), cap})


def _groups(base, phase, tokens, batch, allow_tensor_core, tune_overlap=False):
    """Yield groups plus reserved trial slots for coupled final refinements.

    Batch and boundary tiles are coupled: picking batch on the capacity-only
    tile and never revisiting it can freeze a serial winner after a much better
    tile is found. Start with joint tile4/batch probes, then explicitly revisit
    batch after kernel, row-reduction and window changes. This is still bounded
    search, not a global optimum or a claim that tile4 wins on every GPU.
    """
    batches = _batch_choices(base, batch)
    overlap_reserve = int(tune_overlap and phase == "training" and "overlap" in base)
    final_reserve = len(batches)+overlap_reserve
    if phase == 'decode' or tokens == 1:
        yield 'decode_batch', [dict(batch_tile=t) for t in batches], 0
        return
    # Original options/strict control are measured separately. These probes do
    # not replace defaults or alter parameters; candidates must pass the selected policy.
    yield 'joint_batch_boundary', [dict(recurrence='wy', wy_precision='fp32',
        wy_tensor_warps=1, wy_value_tile=4, batch_tile=t) for t in batches], final_reserve
    if allow_tensor_core:
        # Direct low-precision candidates are distinct from compensated dots.
        # Probe them early, with complete current-input accuracy validation.
        direct = [dict(recurrence='wy', wy_precision='bf16', wy_chunk_size=c,
                       wy_tensor_warps=w, wy_tensor_backward=False,
                       wy_tensor_boundary=False) for c in (32,64) for w in (1,2,4)]
        direct += [dict(recurrence='wy', wy_precision='fp32', wy_core_precision='bf16',
                        wy_tensor_backward=False, wy_tensor_boundary=True,
                        wy_tensor_warps=w) for w in (1,2,4)]
        if phase == 'training':
            direct += [dict(recurrence='wy', wy_precision='fp32', wy_core_precision='bf16',
                            wy_tensor_backward=True, wy_tensor_boundary=boundary,
                            wy_tensor_warps=w) for boundary in (False,True) for w in (1,2,4)]
        direct.append(dict(recurrence='wy', wy_precision='bf16', wy_core_precision='bf16',
                           wy_tensor_backward=phase=='training', wy_tensor_boundary=True, wy_tensor_warps=2))
        # Larger microchunks must be tested jointly with direct core products:
        # a slow C32 core must not prevent discovering a profitable C64 kernel.
        joint = [dict(recurrence='wy', wy_precision='fp32', wy_core_precision='bf16',
                      wy_chunk_size=64, wy_tensor_backward=phase=='training',
                      wy_tensor_boundary=boundary, wy_tensor_warps=2)
                 for boundary in ((False,True) if phase=='training' else (True,))]
        yield 'direct_bf16_products', joint+direct, final_reserve+30
    modes = [dict(recurrence='wy', wy_precision='fp32', wy_chunk_size=c,
                  wy_tensor_warps=1) for c in (16,32,64)]
    modes += [dict(recurrence='recurrent', wy_precision='fp32')]
    if allow_tensor_core:
        modes += [dict(recurrence='wy', wy_precision='bf16x6', wy_chunk_size=c,
                       wy_tensor_warps=w) for c in (32,64) for w in (1,2,4)]
    # Reserve the independent core routes, reductions and finite-window probes.
    # The 56-trial default also reserves direct-dot probes without dropping late schedule refinements.
    yield 'mode_chunk_warps', modes, final_reserve+12+(3 if phase=='training' else 0)
    core = ([dict(recurrence='wy', wy_tensor_boundary=False, wy_parallel_solve=True)]
            if phase == 'training' else [])
    if allow_tensor_core:
        core += [dict(recurrence='wy', wy_precision='fp32', wy_tensor_backward=False,
                      wy_tensor_boundary=True, wy_core_precision='bf16x6', wy_tensor_warps=w) for w in (1,2,4)]
        if phase == 'training':
            core += [dict(recurrence='wy', wy_precision='fp32', wy_tensor_backward=True,
                          wy_tensor_boundary=False, wy_core_precision='bf16x6', wy_tensor_warps=w) for w in (1,2,4)]
            core += [dict(recurrence='wy', wy_precision='fp32', wy_tensor_backward=True,
                          wy_tensor_boundary=True, wy_core_precision='bf16x6', wy_tensor_warps=w) for w in (1,2,4)]
            core += [dict(recurrence='wy', wy_precision='bf16x6', wy_tensor_backward=True,
                          wy_tensor_boundary=True, wy_core_precision='bf16x6', wy_tensor_warps=4)]
    yield 'independent_tensor_core', core, final_reserve+6+(3 if phase=='training' else 0)
    if phase == 'training':
        yield 'gradient_rows', [dict(parallel_param_grads=False)] + [
            dict(parallel_param_grads=True,param_grad_rows=r) for r in (128,256,512)], final_reserve+6
    yield 'parallel_shell', [dict(parallel_shell=True),dict(parallel_shell=False)], final_reserve+5
    yield 'boundary_refine', [dict(wy_value_tile=t) for t in (8,16,32,0,2,1)], final_reserve+4
    windows = []
    current_window = min(tokens, base['window_size'] or base['chunk_size'])
    if phase=='training' and base['state_stride']>1 and current_window<tokens:
        # An entrance checkpoint for every outer window removes sparse-window
        # replay, at the cost of more state tape. The normal estimate/peak gates
        # must approve that extra storage. Earlier groups keep window unchanged.
        windows.append(dict(state_stride=1))
    # Include larger finite windows before the remaining small-window probes,
    # so long-sequence plans can amortize launch/replay without unbounded tape.
    for window in (4096,8192,512,1024,256,2048) if tokens>2048 else (512,1024,256,2048):
        size = min(tokens,window)
        patch = dict(window_size=size)
        if phase=='training' and base['state_stride']>1 and size<tokens:
            patch['state_stride'] = 1
        windows.append(patch)
    yield 'window_checkpoint', windows, final_reserve
    yield 'batch_revisit', [dict(batch_tile=t) for t in batches], overlap_reserve
    if overlap_reserve:
        yield 'activation_overlap', [dict(overlap=False),dict(overlap=True)], 0


def _reference_failures(validation):
    """Small JSON-safe diagnostics retained even when no candidate is timed."""
    fields = ('valid','passed','atol','rtol','max_abs','max_scaled_error',
              'elements_outside_tolerance','actual_dtype','reference_dtype','error','worst_scaled')
    return [dict(tensor=key, **{field:value[field] for field in fields if field in value})
            for key,value in validation.get('vs_fp64',{}).items()
            if not value.get('valid') or not value.get('passed')]


def _reference_error(dtype, validation, cotangents=None):
    failures = _reference_failures(validation)
    details = '; '.join(f"{v['tensor']}: atol={v.get('atol')}, rtol={v.get('rtol')}, "
                        f"max_scaled={v.get('max_scaled_error')}, outside={v.get('elements_outside_tolerance')}"
                        for v in failures[:5])
    probe = ''
    if cotangents and cotangents.get('source') in ('supplied','seeded_unit'):
        probe = (f"; cotangents={cotangents['source']}, dy_rms={cotangents['dy']['rms']}, "
                 f"ds_rms={cotangents['ds']['rms']}")
    return ('strict reference fails the unchanged FP64 accuracy budget '
            f"(activation_dtype={_dtype_name(dtype)}, budgets={_budgets(dtype)}"+
            ('; '+details if details else '')+probe+')')


def _read_cache(path, key):
    if path is None:
        return _MEMORY_CACHE.get(key)
    try:
        doc = json.loads(Path(path).read_text())
        return doc.get('entries', {}).get(key) if doc.get('schema') == SCHEMA else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _write_cache(path, key, options, selection=None):
    entry = {'options': options}
    if selection is not None: entry['selection'] = selection
    if path is None:
        _MEMORY_CACHE[key] = entry
        return
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
        if doc.get('schema') != SCHEMA or not isinstance(doc.get('entries'), dict):
            doc = {'schema': SCHEMA, 'entries': {}}
    except (OSError, ValueError, TypeError, AttributeError):
        doc = {'schema': SCHEMA, 'entries': {}}
    doc['entries'][key] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(_json(doc)+'\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def _cached_options(entry, base, phase, tokens, allow_tensor_core):
    if not isinstance(entry, dict) or not isinstance(entry.get('options'), dict):
        return None
    candidate = entry['options']
    if candidate.keys() != base.keys() or any(candidate[k] != base[k] for k in base if k not in TUNABLE):
        return None
    if not allow_tensor_core and (candidate['wy_precision'] != 'fp32' or
                                  candidate['wy_tensor_backward'] or candidate['wy_tensor_boundary']):
        return None
    if candidate.get('wy_precision') not in ('fp32', 'bf16x6', 'bf16') or candidate.get('recurrence') not in ('auto', 'wy', 'recurrent'):
        return None
    if candidate.get('wy_core_precision', 'bf16x6') not in ('bf16x6', 'bf16'): return None
    allowed = {'wy_chunk_size': (16, 32, 64), 'wy_value_tile': (0, 1, 2, 4, 8, 16, 32),
               'wy_tensor_warps': (1, 2, 4), 'param_grad_rows': (128, 256, 512)}
    if any(candidate[k] not in values for k, values in allowed.items()): return None
    if any(type(candidate[k]) is not int or not 0 <= candidate[k] < 2**31 for k in ('batch_tile','window_size')):
        return None
    if type(candidate['state_stride']) is not int or not 1 <= candidate['state_stride'] <= min(base['state_stride'],2**31-1):
        return None
    if base['batch_tile'] and (not candidate['batch_tile'] or candidate['batch_tile'] > base['batch_tile']):
        return None
    if any(not isinstance(candidate[k], bool) for k in ('parallel_param_grads','parallel_shell',
        'wy_tensor_backward','wy_tensor_boundary','wy_parallel_solve')): return None
    return _canonical(candidate, phase, tokens)


def _stability_settings(finalist_count, finalist_rounds, finalist_repeats, min_improvement):
    if (any(type(v) is not int for v in (finalist_count,finalist_rounds,finalist_repeats)) or
            not 2 <= finalist_count <= 8 or not 2 <= finalist_rounds <= 32 or not 1 <= finalist_repeats <= 100):
        raise ValueError('finalist_count in [2,8], finalist_rounds in [2,32], finalist_repeats in [1,100] required')
    if isinstance(min_improvement,bool) or not isinstance(min_improvement,(int,float)) or not math.isfinite(min_improvement) or not 0 <= min_improvement < 1:
        raise ValueError('min_improvement must be finite and in [0,1)')
    maximum=max(k*k*math.ceil(finalist_rounds/k) for k in range(1,finalist_count+1))
    return dict(method='balanced_finalists_v1',finalist_count=finalist_count,
                requested_rounds=finalist_rounds,repeats=finalist_repeats,
                min_improvement=float(min_improvement),required_win_fraction=.75,
                max_finalist_evaluations=maximum,
                interpretation='bounded repeated measurements, not a statistical confidence guarantee')


def _timing_samples(row, expected=None):
    host,events=row.get('samples_host_ms'),row.get('samples_event_ms')
    if not isinstance(host,list) or not isinstance(events,list) or not host or len(host)!=len(events):
        return False
    if expected is not None and len(host)!=expected: return False
    return all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in (*host,*events))


def _quartile(values, q):
    ordered=sorted(values); position=(len(ordered)-1)*q
    lower=int(position); upper=min(lower+1,len(ordered)-1)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)


def _timing_distribution(values):
    median=statistics.median(values)
    return dict(median=median,mad=statistics.median(abs(x-median) for x in values),
                q25=_quartile(values,.25),q75=_quartile(values,.75),minimum=min(values),maximum=max(values))


def _confirm_finalists(runner, report, *, budget_bytes, warmup, settings):
    """Fresh sessions, identical objective, complete Latin-order cycles.

    Discovery results only form a shortlist. No discovery timing participates
    in the final decision. The original qualified control is retained as the
    incumbent when possible; a candidate must win >=75% of paired rounds by
    the explicit minimum effect. Accuracy/capacity failures invalidate it.
    """
    accepted=[(i,row) for i,row in enumerate(report['candidates']) if row.get('accepted')]
    if not accepted: return None
    ranked=sorted(accepted,key=lambda item:(item[1]['host_ms_median'],item[0]))
    incumbent=accepted[0]
    selected=ranked[:settings['finalist_count']]
    if incumbent not in selected:
        selected[-1]=incumbent
    selected=sorted(selected,key=lambda item:item[0])
    count=len(selected);rounds=count*math.ceil(settings['requested_rounds']/count)
    confirmation={'method':settings['method'],'objective':report['objective'],
        'requested_rounds':settings['requested_rounds'],'effective_rounds':rounds,
        'repeats_per_visit':settings['repeats'],'warmup_per_visit':warmup,
        'minimum_effect':settings['min_improvement'],'required_win_fraction':settings['required_win_fraction'],
        'candidate_indices':[i for i,_ in selected],'initial_incumbent':incumbent[0],
        'round_order':[], 'visits':[], 'summaries':[], 'comparisons':[],
        'interpretation':settings['interpretation']}
    report['confirmation']=confirmation
    results={i:[] for i,_ in selected};rejected=set()
    for round_index in range(rounds):
        order=selected[round_index%count:]+selected[:round_index%count]
        confirmation['round_order'].append([i for i,_ in order])
        for position,(index,candidate) in enumerate(order):
            if index in rejected: continue
            options=candidate['options']
            visit={'candidate_index':index,'round':round_index,'position':position}
            try:
                estimate=runner.estimate(options);visit['estimated_incremental_bytes']=estimate
                if estimate>budget_bytes:
                    visit.update(accepted=False,reason='estimated_capacity')
                else:
                    visit.update(runner.evaluate(options,measure=True,warmup=warmup,repeats=settings['repeats']))
                    if visit.get('peak_incremental_bytes',budget_bytes+1)>budget_bytes:
                        visit.update(accepted=False,reason='measured_capacity')
                    if visit.get('accepted'):
                        if not _timing_samples(visit,settings['repeats']):
                            visit.update(accepted=False,reason='invalid_timing')
                        else:
                            visit['host_ms_median']=statistics.median(visit['samples_host_ms'])
                            visit['event_ms_median']=statistics.median(visit['samples_event_ms'])
            except Exception as exc:
                visit.update(accepted=False,reason='execution_error',error=str(exc))
                if any(word in str(exc).lower() for word in ('illegal memory access','device-side assert','misaligned address','unspecified launch failure')):
                    confirmation['visits'].append(visit)
                    report.update(status='device_error',error=str(exc))
                    raise AutotuneError('CUDA context failure during finalist confirmation; stop using this context',report) from exc
            if not visit.get('accepted'):
                rejected.add(index)
                candidate['exploration_accepted']=candidate['accepted']
                candidate['accepted']=False
                candidate['reason']='confirmation_'+visit.get('reason','accuracy')
                candidate['confirmation_rejected']=True
                candidate['confirmation_rejection_reason']=visit.get('reason','accuracy')
                # Retain diagnostics but never serialize a NaN timing value.
                for field in ('host_ms_median','event_ms_median','samples_host_ms','samples_event_ms'):
                    value=visit.get(field)
                    if value is not None:
                        numbers=value if isinstance(value,list) else [value]
                        if not all(type(v) in (int,float) and math.isfinite(v) for v in numbers):
                            visit['invalid_'+field]=str(value);visit.pop(field,None)
            confirmation['visits'].append(visit)
            results[index].append(visit)
    survivors=[]
    for index,candidate in selected:
        if index in rejected or len(results[index])!=rounds: continue
        host=[row['host_ms_median'] for row in results[index]]
        event=[row['event_ms_median'] for row in results[index]]
        summary={'candidate_index':index,'host_ms':_timing_distribution(host),
                 'event_ms':_timing_distribution(event),'round_host_ms':host,'round_event_ms':event}
        confirmation['summaries'].append(summary)
        survivors.append((index,candidate,summary))
    if not survivors:
        confirmation['status']='no_valid_finalist';return None
    current=next((item for item in survivors if item[0]==incumbent[0]),survivors[0])
    confirmation['incumbent_survived']=current[0]==incumbent[0]
    for candidate in sorted(survivors,key=lambda item:(item[2]['host_ms']['median'],item[0])):
        if candidate[0]==current[0]: continue
        ratios=[a/b for a,b in zip(candidate[2]['round_host_ms'],current[2]['round_host_ms'])]
        threshold=1-settings['min_improvement'];wins=sum(r<=threshold for r in ratios)
        median_ratio=statistics.median(ratios)
        replace=(median_ratio<threshold and wins>=math.ceil(settings['required_win_fraction']*rounds))
        confirmation['comparisons'].append({'incumbent_index':current[0],'candidate_index':candidate[0],
            'paired_ratios':ratios,'median_ratio':median_ratio,'wins_by_minimum_effect':wins,
            'required_wins':math.ceil(settings['required_win_fraction']*rounds),'replace':replace})
        if replace: current=candidate
    confirmation.update(status='selected',selected_index=current[0],
        selected_host_ms_median=current[2]['host_ms']['median'],selected_event_ms_median=current[2]['event_ms']['median'])
    return current[1]


def _search(runner, base, spec, key_material, *, budget_bytes, max_candidates,
            warmup, repeats, cache_path, allow_tensor_core, accuracy_policy='strict',
            tune_overlap=False, fixed_window=False, finalist_count=4, finalist_rounds=4,
            finalist_repeats=7, min_improvement=.02):
    started = time.perf_counter()
    if not allow_tensor_core:
        base = dict(base, wy_precision='fp32', wy_tensor_backward=False, wy_tensor_boundary=False)
    policy = accuracy_policy_metadata(accuracy_policy)
    stability = _stability_settings(finalist_count,finalist_rounds,finalist_repeats,min_improvement)
    key_material = dict(key_material, accuracy_policy=policy, tune_overlap=tune_overlap, fixed_window=fixed_window, stability=stability,
                        discovery_warmup=warmup, discovery_repeats=repeats)
    key = _digest(key_material)
    report = {'schema': SCHEMA, 'key': key, 'key_material': key_material, 'status': 'starting',
              'phase': spec['phase'], 'objective': 'forward_backward' if spec['phase']=='training' else spec['phase'],
              'budget_bytes': budget_bytes, 'max_candidates': max_candidates, 'warmup': warmup,
              'repeats': repeats, 'cache_hit': False, 'candidates': [], 'packages_installed': [],
              'accuracy_policy': policy, 'accuracy_dtype': _dtype_name(spec['dtype']), 'accuracy_budgets': _budgets(spec['dtype']),
              'overlap_search_enabled': tune_overlap and spec['phase']=='training',
              'fixed_window': fixed_window, 'stability':stability,
              'max_measurement_evaluations':max_candidates+stability['max_finalist_evaluations'],
              'max_timed_objective_calls':max_candidates*repeats+stability['max_finalist_evaluations']*finalist_repeats,
              'max_warmup_objective_calls':(max_candidates+stability['max_finalist_evaluations'])*warmup,
              'measurement_bound_scope':'excludes reference preparation; each evaluation also performs one current-input accuracy probe',
              'search_stages': [], 'cotangents':getattr(runner,'cotangent_metadata',{'source':'unspecified_test_adapter'}),
              'accuracy_contract': 'fixed existing benchmark budgets vs same-valued FP64 recurrent oracle AND same-projection strict WY/serial-reduction control; no adaptive relaxation; current-input probe is not proof for all data',
              'memory_contract': 'incremental candidate torch allocated bytes above caller residency; includes isolated clones, cotangents, outputs, tape, scratch and returned gradients; excludes CUDA library internals, calibration references and CPU reference tensors; conservative preflight plus measured rejection, not a CUDA allocation quota',
              'timing_contract': 'synchronized host time selects winner; CUDA event intervals also reported; fresh full forward+backward for training; clone/setup/validation/cache persistence excluded from steady samples',
              'state_contract': 'isolated detached clones; autograd.grad never writes user .grad; exact supplied cotangents or independent private unit probes; selected options fixed through forward/recompute/backward',
              'search': 'bounded joint batch/boundary probes, mode/chunk/warp, independent core Tensor Core/solve and memory-gated window/checkpoint search, reserved final batch revisit; original candidate retained; not exhaustive or a performance guarantee'}
    if accuracy_policy in ('fla_comparable', 'fla_distribution'):
        report['accuracy_contract'] = policy
    phase, tokens = spec['phase'], spec['shape'][-2]
    batch = spec['shape'][0] if len(spec['shape']) == 3 else 1
    reference = _canonical(dict(base, wy_precision='fp32', parallel_param_grads=False,
                                wy_tensor_warps=1, wy_value_tile=0, param_grad_rows=256, parallel_shell=False,
                                wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False), phase, tokens)
    try:
        report['reference_validation'] = runner.prepare_references(reference)
        reference_ready = (report['reference_validation']['passed'] if accuracy_policy == 'strict'
                           else report['reference_validation'].get('policy_reference_valid', False))
        if not reference_ready:
            report.update(status='reference_failed', reference_failures=_reference_failures(report['reference_validation']),
                          tuning_wall_ms=(time.perf_counter()-started)*1000)
            raise AutotuneError(_reference_error(spec['dtype'], report['reference_validation'], report['cotangents'])
                if accuracy_policy == 'strict' else 'official FLA/FP64 policy references are invalid; no candidate was timed', report)
    except AutotuneError:
        raise
    except Exception as exc:
        report['reference_capacity'] = getattr(runner, 'reference_capacity', [])
        report.update(status='reference_failed', error=str(exc), tuning_wall_ms=(time.perf_counter()-started)*1000)
        raise AutotuneError('autotune reference validation failed: '+str(exc), report) from exc

    seen = {}
    def evaluate(options, cached=False, *, limit=None, stage=None):
        options = _canonical(options, phase, tokens)
        if fixed_window and phase != 'decode' and tokens > 1:
            options.update({k:base[k] for k in ('chunk_size','window_size','state_stride')})
        signature = _json(options)
        if signature in seen: return seen[signature]
        if len(report['candidates']) >= min(max_candidates, max_candidates if limit is None else limit): return None
        row = {'options': options, 'cached_candidate': cached, 'search_stage': stage}
        try:
            estimate = runner.estimate(options)
            row['estimated_incremental_bytes'] = estimate
            if estimate > budget_bytes:
                row.update(accepted=False, reason='estimated_capacity')
            else:
                row.update(runner.evaluate(options, measure=not cached, warmup=warmup, repeats=repeats))
                if row.get('peak_incremental_bytes', budget_bytes+1) > budget_bytes:
                    row.update(accepted=False, reason='measured_capacity')
                if row.get('accepted') and not cached:
                    if not _timing_samples(row,repeats):
                        row.update(accepted=False, reason='invalid_timing', invalid_host_ms=str(row.get('host_ms_median')))
                        for field in ('host_ms_median','event_ms_median','samples_host_ms','samples_event_ms'):
                            row.pop(field,None)
                    else:
                        row['host_ms_median']=statistics.median(row['samples_host_ms'])
                        row['event_ms_median']=statistics.median(row['samples_event_ms'])
        except Exception as exc:
            row.update(accepted=False, reason='execution_error', error=str(exc))
            # An illegal access/assert can poison the CUDA context. Continuing
            # to benchmark it would produce misleading timings and diagnostics.
            if any(word in str(exc).lower() for word in ('illegal memory access','device-side assert','misaligned address','unspecified launch failure')):
                report['candidates'].append(row)
                report.update(status='device_error', error=str(exc), tuning_wall_ms=(time.perf_counter()-started)*1000)
                raise AutotuneError('CUDA context failure during autotune; stop using this context', report) from exc
        report['candidates'].append(row); seen[signature] = row
        return row

    cached_record = _read_cache(cache_path, key)
    entry = _cached_options(cached_record, base, phase, tokens, allow_tensor_core)
    if entry is not None and not tune_overlap and entry.get('overlap') != base.get('overlap'):
        entry = None
    if entry is not None and fixed_window and any(entry[k] != base[k] for k in ('chunk_size','window_size','state_stride')):
        entry = None
    winner = evaluate(entry, cached=True) if entry is not None else None
    if winner and winner['accepted']:
        report['cache_hit'] = True
        report['cache_decision'] = 'current accuracy/capacity revalidated; prior selected plan reused without fresh performance claim'
        report['cached_selection'] = cached_record.get('selection')
    else:
        # A failed cached plan is never silently accepted, and is eligible for
        # timing only through a fresh evaluation rather than a stale sample.
        if entry is not None: seen.pop(_json(entry), None)
        winner = None
        for options in (reference, _canonical(base, phase, tokens)):
            candidate = evaluate(options)
            if candidate and candidate['accepted'] and (winner is None or candidate['host_ms_median'] < winner['host_ms_median']):
                winner = candidate
        for name, group, reserve in _groups(base, phase, tokens, batch, allow_tensor_core, tune_overlap):
            anchor = dict(winner['options'] if winner else reference)
            before = len(report['candidates'])
            # Reserve slots only for later groups; all calls still share the
            # user's hard candidate-count limit, including rejected trials.
            limit = max(0, max_candidates-reserve)
            for patch in group:
                candidate = evaluate(anchor | patch, limit=limit, stage=name)
                if candidate and candidate['accepted'] and (winner is None or candidate['host_ms_median'] < winner['host_ms_median']):
                    winner = candidate
            report['search_stages'].append({'name':name, 'new_candidates':len(report['candidates'])-before,
                'cumulative_candidates':len(report['candidates']), 'stage_limit':limit,
                'selected_batch_tile':winner['options']['batch_tile'] if winner else None})
    if winner is None:
        report.update(status='no_valid_candidate', tuning_wall_ms=(time.perf_counter()-started)*1000)
        raise AutotuneError('no candidate met the selected accuracy policy and capacity budgets', report)
    if not report['cache_hit']:
        winner=_confirm_finalists(runner,report,budget_bytes=budget_bytes,warmup=warmup,settings=stability)
        if winner is None:
            report.update(status='no_valid_finalist',tuning_wall_ms=(time.perf_counter()-started)*1000)
            raise AutotuneError('no finalist survived fresh accuracy/capacity/timing confirmation',report)
    score = None if report['cache_hit'] else report['confirmation']['selected_host_ms_median']
    report.update(status='passed', selected_options=winner['options'],
                  selected_host_ms_median=score,
                  tuning_wall_ms=(time.perf_counter()-started)*1000)
    try:
        selection=(report.get('cached_selection') if report['cache_hit'] else
                   dict(objective=report['objective'],method=stability['method'],
                        selected_host_ms_median=score,confirmation=report['confirmation']))
        _write_cache(cache_path, key, winner['options'],selection=selection)
    except OSError as exc:
        report['cache_write_error'] = str(exc)
    report['tuning_wall_ms'] = (time.perf_counter()-started)*1000
    return TunedPlan(key, _json(winner['options']), _json(spec), _json(report))


@lru_cache(maxsize=8)
def _file_digest(path, size, mtime_ns):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''): digest.update(chunk)
    return digest.hexdigest()


def _build_identity(extension):
    path = getattr(extension, '__file__', None)
    result = {'abi': extension.binding_api_version(), 'file': str(path) if path else None}
    if path and Path(path).is_file():
        stat = Path(path).stat()
        result['sha256'] = _file_digest(str(path), stat.st_size, stat.st_mtime_ns)
    package = Path(__file__).resolve().parent
    result['python_sources'] = {name: hashlib.sha256((package/name).read_bytes()).hexdigest()
                                for name in ('autotune.py','module.py','accuracy_metrics.py','fla_reference.py')}
    return result


def _cotangent_record(value, source=None):
    """Describe exact stored probes without changing their values or scale."""
    source = value if source is None else source
    record = {'shape':list(source.shape), 'dtype':str(source.dtype),
              'device':str(source.device), 'stride':list(source.stride())}
    data = value.double()
    maximum = float(data.abs().max()) if value.numel() else 0.
    # Scaled moments avoid overflow even for finite FP64 cotangents.
    unit = data/maximum if maximum else data
    record.update(max_abs=maximum,
                  rms=maximum*math.sqrt(float(unit.square().mean())) if maximum else 0.,
                  mean_abs=maximum*float(unit.abs().mean()) if maximum else 0.)
    return record


def _explicit_cotangents(torch, x, initial, phase, cotangents):
    if phase != 'training':
        raise ValueError('explicit cotangents require phase=training')
    if not isinstance(cotangents,(tuple,list)) or len(cotangents)!=2:
        raise ValueError('cotangents must be a (dy, ds) pair')
    values, records = [], {}
    for name,value,reference in zip(('dy','ds'),cotangents,(x,initial)):
        if not torch.is_tensor(value):
            raise TypeError(name+' cotangent must be a tensor')
        if value.layout != torch.strided:
            raise ValueError(name+' cotangent must have strided layout')
        if tuple(value.shape)!=tuple(reference.shape) or value.dtype!=reference.dtype or value.device!=reference.device:
            raise ValueError(name+' cotangent must match output shape, storage dtype and device exactly')
        # No cast or rescaling: BF16 dy and FP32 ds retain the supplied stored
        # values. The CPU copy is isolated even if the caller supplied CPU data.
        copied = value.detach().to(device='cpu').clone()
        # Validate on the CPU copy: allocating a full GPU finite mask here
        # would escape the candidate/validation memory accounting.
        if not bool(torch.isfinite(copied).all()):
            raise ValueError(name+' cotangent must be finite')
        values.append(copied)
        records[name] = _cotangent_record(copied,value)
    return tuple(values), {'source':'supplied', **records}


class _TorchRunner:
    def __init__(self, torch, x, params, cfg, initial, phase, dtype, budget_bytes, validation_budget_bytes, owned_cache_bytes=0, cotangents=None, accuracy_policy='strict', fla_chunk_size=64):
        from .module import WeightCacheSession, native_forward
        self.torch, self.x, self.params, self.cfg, self.initial = torch, x, params, cfg, initial
        self.phase, self.dtype = phase, dtype
        self.session_class, self.forward = WeightCacheSession, native_forward
        self.device = x.device
        self.budget_bytes, self.owned_cache_bytes = budget_bytes, owned_cache_bytes
        self.validation_budget_bytes = validation_budget_bytes
        self.reference_capacity = []
        self.accuracy_policy = accuracy_policy_metadata(accuracy_policy)['name']
        self.fla_chunk_size, self.fla, self.fla_identity = fla_chunk_size, None, None
        self.parameter_slices = parameter_gradient_slices(cfg) if accuracy_policy in ('fla_comparable', 'fla_distribution') else None
        if accuracy_policy in ('fla_comparable', 'fla_distribution'):
            from .fla_reference import fla_loop, fla_metadata
            self.fla_forward = fla_loop
            self.fla_identity = fla_metadata(dtype=str(dtype).removeprefix('torch.'))
        self.accuracy_dtype = _dtype_name(x.dtype)
        if _dtype_name(dtype) != self.accuracy_dtype:
            raise ValueError('runner dtype differs from activation storage dtype')
        self.budgets = _budgets(self.accuracy_dtype)
        if cotangents is not None:
            (self.dy,self.ds),self.cotangent_metadata = _explicit_cotangents(torch,x,initial,phase,cotangents)
        elif phase=='training':
            # Preserve the original independent unit-scale stress probes.
            # This private generator never advances user CPU or CUDA RNG.
            generator = torch.Generator(device='cpu').manual_seed(230017)
            self.dy = torch.randn(tuple(x.shape),generator=generator,dtype=torch.float32).to(dtype)
            self.ds = torch.randn(tuple(initial.shape),generator=generator,dtype=torch.float32).to(initial.dtype)
            self.cotangent_metadata = {'source':'seeded_unit', 'seed':230017,
                'dy':_cotangent_record(self.dy), 'ds':_cotangent_record(self.ds)}
        else:
            self.dy = self.ds = None
            self.cotangent_metadata = {'source':'not_used'}
        self.cotangent_key = {k:v for k,v in self.cotangent_metadata.items() if k not in ('dy','ds')}
        for name in ('dy','ds'):
            if name in self.cotangent_metadata:
                self.cotangent_key[name] = {k:v for k,v in self.cotangent_metadata[name].items()
                                           if k not in ('max_abs','rms','mean_abs')}
        self.reference, self.oracle = None, None

    @staticmethod
    def backend(options):
        return {k:v for k,v in options.items() if k not in SCHEDULE_DEFAULTS}

    def _cotangents(self, xx, ii, values=None):
        if self.phase != 'training': return None
        dy, ds = (self.dy, self.ds) if values is None else values
        return (dy.to(device=self.device, dtype=xx.dtype),
                ds.to(device=self.device, dtype=ii.dtype))

    def _one(self, xx, pp, ii, options, session, cotangents, *, copy_result):
        torch = self.torch
        with torch.set_grad_enabled(self.phase == 'training'):
            y, state = self.forward(xx, pp, self.cfg, initial=ii, session=session, **options)
            values = {'outputs': y, 'cache': state}
            if self.phase == 'training':
                grads = torch.autograd.grad((y,state),(xx,pp,ii),cotangents)
                values.update(zip(('dx','dparams','dinitial'),grads))
            return {k:v.detach().cpu() for k,v in values.items()} if copy_result else None

    def _clones(self, dtype=None, x=None, initial=None):
        dtype = self.dtype if dtype is None else dtype
        state_dtype = self.torch.float64 if dtype == self.torch.float64 else self.torch.float32
        return tuple(v.detach().to(device=self.device,dtype=t).clone().requires_grad_(self.phase=='training')
                     for v,t in (((self.x if x is None else x),dtype),(self.params,dtype),
                                 ((self.initial if initial is None else initial),state_dtype)))

    def _collect(self, options, dtype=None, *, x=None, initial=None, cotangents_cpu=None, label='reference'):
        torch = self.torch
        estimate = self.estimate(options, dtype=dtype, x=x, initial=initial)
        record = {'reference': label, 'estimated_incremental_bytes': estimate,
                  'budget_bytes': self.validation_budget_bytes,
                  'workspace_query': 'original dtype element count; FP64 recurrent/fp32/serial oracle uses a proven conservative count, scaled to eight-byte elements'}
        self.reference_capacity.append(record)
        if estimate > self.validation_budget_bytes:
            record.update(passed=False, reason='estimated_capacity')
            raise RuntimeError(label+' exceeds calibration memory budget before allocation')
        torch.cuda.synchronize(self.device)
        baseline = torch.cuda.memory_allocated(self.device)-self.owned_cache_bytes
        torch.cuda.reset_peak_memory_stats(self.device)
        xx, pp, ii = self._clones(dtype, x=x, initial=initial)
        cotangents = self._cotangents(xx, ii, cotangents_cpu)
        with self.session_class(pp, **self.backend(options)) as session:
            result = self._one(xx, pp, ii, options, session, cotangents, copy_result=True)
        record['peak_incremental_bytes'] = max(0,torch.cuda.max_memory_allocated(self.device)-baseline)
        record['passed'] = record['peak_incremental_bytes'] <= self.validation_budget_bytes
        if not record['passed']:
            record['reason'] = 'measured_capacity'
            raise RuntimeError(label+' exceeds measured calibration memory budget')
        return result

    def _collect_fla(self):
        # Actual full-B official execution preserves BF16 leaf-gradient rounding.
        # A per-sample cast/sum here would change the baseline numerical contract.
        torch = self.torch
        b = self.x.shape[0] if self.x.ndim == 3 else 1
        n, cfg = self.x.shape[-2], self.cfg
        width = cfg.dim + cfg.heads*(2*cfg.key_dim+cfg.value_dim)
        estimate = (64*cfg.loops*b*n*width + 12*self.params.numel() +
                    16*self.initial.numel() + 4*self.x.numel())
        record = {'reference':'official_fla', 'estimated_incremental_bytes':estimate,
                  'budget_bytes':self.validation_budget_bytes,
                  'workspace_query':'conservative full-module tape estimate, not a bound on installed FLA/CUDA-library internals'}
        self.reference_capacity.append(record)
        if estimate > self.validation_budget_bytes:
            record.update(passed=False, reason='estimated_capacity')
            raise RuntimeError('official FLA exceeds calibration memory estimate budget before allocation')
        torch.cuda.synchronize(self.device)
        baseline = torch.cuda.memory_allocated(self.device)-self.owned_cache_bytes
        torch.cuda.reset_peak_memory_stats(self.device)
        xx, pp, ii = self._clones()
        cotangents = self._cotangents(xx, ii)
        with torch.set_grad_enabled(self.phase == 'training'):
            y, state = self.fla_forward(xx, pp, cfg, initial=ii,
                mode='decode' if self.phase == 'decode' else 'chunk', chunk_size=self.fla_chunk_size)
            values = {'outputs':y, 'cache':state}
            if self.phase == 'training':
                values.update(zip(('dx','dparams','dinitial'),
                    torch.autograd.grad((y,state),(xx,pp,ii),cotangents)))
            result = {key:value.detach().cpu() for key,value in values.items()}
        record['peak_incremental_bytes'] = max(0,torch.cuda.max_memory_allocated(self.device)-baseline)
        record['passed'] = record['peak_incremental_bytes'] <= self.validation_budget_bytes
        if not record['passed']:
            record['reason'] = 'measured_capacity'
            raise RuntimeError('official FLA exceeds measured calibration memory budget')
        return result

    def _policy_metrics(self, actual):
        return fla_comparable_results(self.torch,actual,self.fla,self.oracle,self.budgets,
            parameter_slices=self.parameter_slices,require_cuda=False,
            **({'policy':self.accuracy_policy} if self.accuracy_policy=='fla_distribution' else {}))

    def _metrics(self, actual, reference):
        return {key: tensor_metrics(self.torch, value, reference[key],
                    **self.budgets['gradient' if key in ('dx','dparams','dinitial') else 'forward'],
                    label=key, require_cuda=False) for key,value in actual.items()}

    def prepare_references(self, options):
        self.reference = self._collect(options, label='strict')
        oracle_options = options | dict(recurrence='recurrent', wy_precision='fp32', matmul_precision='fp32',
            wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False,
            allow_tf32=False, parallel_param_grads=False, cache_weights=False, prewarm_weights=False,
            chunk_size=64, window_size=64, batch_tile=1)
        # Run independent samples separately. Full-sequence FP64 outputs and
        # VJPs are assembled on CPU; dparams is the FP64 sum over samples. This
        # bounds reference GPU tape by N*D*loops rather than B*N*D*loops.
        if self.x.ndim == 3:
            pieces = []
            parameter_gradient = None
            for b in range(self.x.shape[0]):
                cotangents = (self.dy[b:b+1],self.ds[:,b:b+1]) if self.phase=='training' else None
                piece = self._collect(oracle_options,self.torch.float64, x=self.x[b:b+1],
                    initial=self.initial[:,b:b+1], cotangents_cpu=cotangents, label='fp64_sample_'+str(b))
                if self.phase == 'training':
                    gradient = piece.pop('dparams')
                    parameter_gradient = gradient if parameter_gradient is None else parameter_gradient+gradient
                pieces.append(piece)
            self.oracle = {key:self.torch.cat([piece[key] for piece in pieces],
                dim=1 if key in ('cache','dinitial') else 0) for key in pieces[0]}
            if parameter_gradient is not None: self.oracle['dparams'] = parameter_gradient
        else:
            self.oracle = self._collect(oracle_options,self.torch.float64,label='fp64')
        metrics = self._metrics(self.reference, self.oracle)
        result = {'passed': all(v['valid'] and v['passed'] for v in metrics.values()), 'vs_fp64': metrics,
                'accuracy_dtype':self.accuracy_dtype, 'accuracy_budgets':self.budgets,
                'capacity': self.reference_capacity,
                'validation_budget_bytes': self.validation_budget_bytes,
                'oracle': 'same stored values promoted to native recurrent FP64, per-sample/window64; full VJPs, CPU FP64 dparams sum; not independent official FLA'}
        if self.accuracy_policy in ('fla_comparable', 'fla_distribution'):
            self.fla = self._collect_fla()
            fla_metrics = self._metrics(self.fla,self.oracle)
            # A fixed-budget FLA tail is recorded, not relabelled a strict pass.
            result.update(fla_vs_fp64=fla_metrics, fla_metadata=self.fla_identity,
                policy_reference_valid=bool(fla_metrics) and bool(metrics) and
                    all(v['valid'] for v in (*fla_metrics.values(),*metrics.values())))
            result['strict_control_'+self.accuracy_policy] = self._policy_metrics(self.reference)
            result['strict_control_selected_policy'] = result['strict_control_'+self.accuracy_policy]
        return result

    def estimate(self, options, *, dtype=None, x=None, initial=None):
        x = self.x if x is None else x
        initial = self.initial if initial is None else initial
        n = x.shape[-2]; b = x.shape[0] if x.ndim == 3 else 1
        active = min(b, options['batch_tile'] or b)
        window = min(n, options['window_size'] or options['chunk_size'])
        chunks = 1+(n-1)//window; tail = n-(chunks-1)*window
        training = self.phase == 'training'
        # FP64 oracle queries use recurrent/fp32/serial-reduction options.
        # For those options planned_workspace_size is type-independent; a
        # BF16 parameter session can only add nonnegative mixed-GEMM scratch.
        # Its element count is therefore a conservative FP64 bound (multiplied
        # by eight below), without allocating a second full parameter probe.
        with self.session_class(self.params, **self.backend(options)) as session:
            workspace = max(session.workspace_size(self.cfg, length, mode, active)
                            for length in (window,tail) for mode in ((False,True) if training else (False,)))
        storage = x.element_size() if dtype is None else (8 if dtype==self.torch.float64 else 4)
        compute = initial.element_size() if dtype is None else (8 if dtype==self.torch.float64 else 4)
        d, loops, state = self.cfg.dim, self.cfg.loops, initial.shape[-1]
        bnd, local, cache = b*n*d, active*window*d, b*loops*state
        # Conservative upper bound for current binding allocations, including
        # scratch growth overlap and clone/cotangent storage. CUDA-library
        # internals are excluded and allocation peaks are checked independently.
        amount = 2*workspace*compute + 12*local*storage + 8*cache*compute
        amount += (4*bnd + 3*self.params.numel())*storage + self.params.numel()*compute
        if training:
            checks = 1+(chunks-1)//options['state_stride']
            amount += (loops+1)*bnd*storage + loops*checks*b*state*compute
            amount += 2*active*state*compute  # both replay-state buffers; can dominate for large convolution caches
        return int(amount + self.owned_cache_bytes)

    def evaluate(self, options, *, measure, warmup, repeats):
        torch = self.torch
        torch.cuda.synchronize(self.device)
        baseline = torch.cuda.memory_allocated(self.device)-self.owned_cache_bytes
        torch.cuda.reset_peak_memory_stats(self.device)
        xx = pp = ii = cotangents = None
        try:
            xx, pp, ii = self._clones()
            cotangents = self._cotangents(xx, ii)
            with self.session_class(pp, **self.backend(options)) as session:
                values = self._one(xx,pp,ii,options,session,cotangents,copy_result=True)
                precise, control = self._metrics(values,self.oracle), self._metrics(values,self.reference)
                accepted = all(v['valid'] and v['passed'] for v in (*precise.values(),*control.values()))
                row = {'accepted': accepted, 'vs_fp64': precise, 'vs_strict': control}
                if self.accuracy_policy in ('fla_comparable', 'fla_distribution'):
                    policy_metrics = self._policy_metrics(values)
                    accepted = bool(policy_metrics) and all(v['valid'] and v['passed'] for v in policy_metrics.values())
                    row.update(accepted=accepted, strict_accuracy_passed=row['accepted'],
                               accuracy_qualification=self.accuracy_policy)
                    row[self.accuracy_policy] = policy_metrics
                if not accepted: row['reason'] = 'accuracy'
                if torch.cuda.max_memory_allocated(self.device)-baseline > self.budget_bytes:
                    accepted = False
                    row.update(accepted=False, reason='measured_capacity')
                if accepted and measure:
                    for _ in range(warmup): self._one(xx,pp,ii,options,session,cotangents,copy_result=False)
                    torch.cuda.synchronize(self.device)
                    host, events = [], []
                    for _ in range(repeats):
                        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        begin = time.perf_counter(); start.record()
                        self._one(xx,pp,ii,options,session,cotangents,copy_result=False)
                        stop.record(); stop.synchronize()
                        host.append((time.perf_counter()-begin)*1000); events.append(start.elapsed_time(stop))
                    row.update(samples_host_ms=host,samples_event_ms=events,
                               host_ms_median=statistics.median(host),event_ms_median=statistics.median(events))
                row['session_stats'] = session.stats()
            row['peak_incremental_bytes'] = max(0, torch.cuda.max_memory_allocated(self.device)-baseline)
            return row
        finally:
            # Context managers drain/close sessions on failure. No user tensor
            # is mutated or released, and no global allocator cache is flushed.
            del xx, pp, ii, cotangents


def autotune(x, params, cfg, initial=None, *, phase='prefill', base_options=None,
             budget_bytes=None, validation_budget_bytes=None, max_candidates=56, warmup=3, repeats=7,
             cache_path=None, allow_tensor_core=True, cotangents=None,
             accuracy_policy='strict', fla_chunk_size=64, tune_overlap=True, fixed_window=False,
             finalist_count=4, finalist_rounds=4, finalist_repeats=7, min_improvement=.02):
    """Calibrate before opening a weight-cache scope; return a frozen plan.

    Training also probes checkpoint/prefetch overlap after kernel selection.
    tune_overlap=False freezes it for controlled A/B experiments. fixed_window
    preserves outer window/chunk/state stride while kernel and batch tiles tune.
    budget_bytes bounds incremental allocated candidate memory, not physical L2
    residency. Omitted budget uses 70% of currently free device memory. First
    tuning/validation time is reported separately from steady samples. Cached
    plans are revalidated on current data; no timings rerun on a valid hit.
    Discovery is followed by bounded, balanced finalist confirmation; only
    fresh confirmation samples select a winner. Near ties retain the incumbent.
    Cache reuse is labeled explicitly and is not a fresh performance guarantee.
    Calibration references have the same cap by default; an explicit larger
    validation_budget_bytes allows the FP64 oracle additional temporary memory.
    For training, optional cotangents=(dy, ds) validates the exact caller VJP;
    they must match output/cache shape, storage dtype and device and be finite.
    No rescaling is applied. None retains independent seeded unit-scale probes.
    accuracy_policy="fla_comparable" retains the original pointwise policy.
    "fla_distribution" explicitly selects the separately versioned distribution
    policy; both require installed official FLA, retain strict diagnostics, and
    never silently change the selected policy after a candidate failure.
    """
    started = time.perf_counter()
    policy = accuracy_policy_metadata(accuracy_policy)
    _stability_settings(finalist_count,finalist_rounds,finalist_repeats,min_improvement)
    if fla_chunk_size not in (16,32,64):
        raise ValueError('fla_chunk_size must be 16, 32 or 64')
    if phase not in ('prefill','training','decode'):
        raise ValueError('phase must be prefill, training or decode')
    if cotangents is not None and phase!='training':
        raise ValueError('explicit cotangents require phase=training')
    if (any(type(v) is not int for v in (max_candidates,warmup,repeats)) or
            max_candidates < 2 or warmup < 0 or repeats < 1):
        raise ValueError('max_candidates>=2, warmup>=0 and repeats>=1 required')
    import torch
    from .module import _backend_options, cache_dtype, cache_shape, load_extension, parameter_count
    if not x.is_cuda or x.dtype not in (torch.float32,torch.bfloat16,torch.float64):
        raise ValueError('autotune requires existing CUDA FP32/BF16/FP64 tensors')
    if accuracy_policy in ('fla_comparable', 'fla_distribution') and x.dtype == torch.float64:
        raise ValueError('official FLA-comparable policy requires FP32 or BF16 storage')
    if x.ndim not in (2,3) or x.shape[-1] != cfg.dim or x.shape[-2] < 1 or (x.ndim==3 and x.shape[0]<1):
        raise ValueError('autotune requires nonempty [T,D] or [B,T,D]')
    if not x.is_contiguous() or not params.is_contiguous():
        raise ValueError('autotune requires contiguous inputs/parameters so isolated clones preserve measured layouts')
    if params.device != x.device or params.dtype != x.dtype or params.ndim!=1 or params.numel()!=parameter_count(cfg):
        raise ValueError('parameters must match input device/dtype and canonical flat configuration')
    if phase == 'decode' and x.shape[-2] != 1:
        raise ValueError('decode tuning requires one token per sequence, with caller-provided prompt cache if needed')
    supplied = dict(base_options or {})
    schedule = {key:supplied.pop(key, default) for key,default in SCHEDULE_DEFAULTS.items()}
    if any(not isinstance(v,int) or v<0 for v in schedule.values()) or not schedule['chunk_size'] or not schedule['state_stride']:
        raise ValueError('invalid tuning schedule')
    base = _backend_options(supplied) | schedule
    allow_tensor_core = bool(allow_tensor_core) and x.dtype != torch.float64
    if not allow_tensor_core:
        base.update(wy_precision='fp32', wy_tensor_backward=False, wy_tensor_boundary=False)
    shape = cache_shape(cfg, x.shape[0] if x.ndim==3 else None)
    owned_cache = initial is None
    if initial is None: initial = torch.zeros(shape,device=x.device,dtype=cache_dtype(x.dtype))
    if not initial.is_contiguous():
        raise ValueError('autotune requires a contiguous cache so isolated clones preserve measured layouts')
    if tuple(initial.shape)!=shape or initial.device!=x.device or initial.dtype!=cache_dtype(x.dtype):
        raise ValueError('initial cache must match shape/device and FP32 state policy')
    with torch.cuda.device(x.device), torch.inference_mode(False):
        extension = load_extension()
        free, total = torch.cuda.mem_get_info(x.device)
        budget_policy = budget_bytes if budget_bytes is not None else '70_percent_current_free'
        if budget_bytes is None: budget_bytes = int(free*.7)
        if type(budget_bytes) is not int or budget_bytes<=0:
            raise ValueError('budget_bytes must be a positive integer')
        validation_policy = validation_budget_bytes if validation_budget_bytes is not None else 'same_as_candidate'
        if validation_budget_bytes is None: validation_budget_bytes = budget_bytes
        if type(validation_budget_bytes) is not int or validation_budget_bytes<=0:
            raise ValueError('validation_budget_bytes must be a positive integer')
        properties = torch.cuda.get_device_properties(x.device)
        spec = {'shape':list(x.shape),'stride':list(x.stride()),'dtype':str(x.dtype),'device':str(x.device),
                'parameter_shape':list(params.shape),'parameter_stride':list(params.stride()),
                'configuration':asdict(cfg),'phase':phase, 'cache_shape':list(initial.shape),
                'cache_dtype':str(initial.dtype),'cache_stride':list(initial.stride())}
        material = {'schema':SCHEMA,'workload':spec,'base_options':base,'budget_policy':budget_policy,'validation_budget_policy':validation_policy,
                    'allow_tensor_core':allow_tensor_core,'max_candidates':max_candidates,'warmup':warmup,'repeats':repeats,
                    'device':{'name':properties.name,'capability':[properties.major,properties.minor],
                              'sms':properties.multi_processor_count,'total_memory':properties.total_memory,
                              'uuid':str(getattr(properties,'uuid','unknown'))},
                    'torch':str(torch.__version__),'cuda':torch.version.cuda,'build':_build_identity(extension),
                    'budgets':_budgets(str(x.dtype)), 'accuracy_policy':policy,
                    'fla_chunk_size':fla_chunk_size if accuracy_policy in ('fla_comparable', 'fla_distribution') else None}
        runner = _TorchRunner(torch,x,params,cfg,initial,phase,x.dtype,budget_bytes,validation_budget_bytes,
                              initial.numel()*initial.element_size() if owned_cache else 0,cotangents=cotangents,
                              accuracy_policy=accuracy_policy,fla_chunk_size=fla_chunk_size)
        if runner.fla_identity is not None: material['official_fla'] = runner.fla_identity
        material['cotangents'] = runner.cotangent_key  # source/layout only; values are revalidated on every call
        try:
            plan = _search(runner,base,spec,material,budget_bytes=budget_bytes,max_candidates=max_candidates,
                           warmup=warmup,repeats=repeats,cache_path=cache_path,allow_tensor_core=allow_tensor_core,
                           accuracy_policy=accuracy_policy, tune_overlap=tune_overlap,
                           fixed_window=fixed_window,finalist_count=finalist_count,
                           finalist_rounds=finalist_rounds,finalist_repeats=finalist_repeats,
                           min_improvement=min_improvement)
        except AutotuneError as exc:
            exc.report.update(tuning_wall_ms=(time.perf_counter()-started)*1000)
            raise
        report = plan.report
        report.update(search_wall_ms=report['tuning_wall_ms'], tuning_wall_ms=(time.perf_counter()-started)*1000)
        return TunedPlan(plan.key, plan._options_json, plan._spec_json, _json(report))


tune = autotune
