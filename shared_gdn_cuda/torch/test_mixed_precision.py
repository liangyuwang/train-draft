"""Real-GPU BF16/TF32 shared-GDN accuracy, state and scheduling regression.

Only installed packages are used. Missing dependencies/extension/GPU => exit 2;
execution or required accuracy failure => exit 1. BF16 has explicit independent
engineering budgets; existing FP32 tests and their budgets are unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

from .accuracy_metrics import classify_accuracy, exact_tensor_metrics, tensor_metrics, validate_tolerances


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('reports/mixed_precision_accuracy.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=5129)
    parser.add_argument('--wy-precision', choices=('fp32', 'bf16x6', 'bf16'), default='fp32')
    parser.add_argument('--wy-core-precision', choices=('bf16x6', 'bf16'), default='bf16x6')
    parser.add_argument('--parallel-param-grads', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--parallel-shell', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--wy-tensor-backward', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--wy-tensor-boundary', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--wy-parallel-solve', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--wy-value-tile', type=int, choices=(0, 1, 2, 4, 8, 16, 32), default=0)
    parser.add_argument('--wy-tensor-warps', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--param-grad-rows', type=int, choices=(128, 256, 512), default=256)
    parser.add_argument('--long-length', type=int, default=32768)
    parser.add_argument('--backward-length', type=int, default=2049)
    parser.add_argument('--accuracy-gate', choices=('fp64', 'both'), default='fp64')
    for name, absolute, relative in (('bf16', .02, .03), ('bf16-grad', .05, .08),
                                     ('fla', .03, .05), ('fla-grad', .08, .10),
                                     ('schedule', .005, .02), ('schedule-grad', .02, .05)):
        parser.add_argument('--'+name+'-atol', type=float, default=absolute)
        parser.add_argument('--'+name+'-rtol', type=float, default=relative)
    args = parser.parse_args(argv)
    if min(args.long_length, args.backward_length) < 0:
        parser.error('lengths must be nonnegative; 0 explicitly disables that long case')
    try:
        for prefix in ('bf16', 'bf16_grad', 'fla', 'fla_grad', 'schedule', 'schedule_grad'):
            validate_tolerances(getattr(args, prefix+'_atol'), getattr(args, prefix+'_rtol'))
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    report = {
        'status': 'starting', 'gpu_execution_attempted': False, 'gpu_executed': False,
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'cases': [], 'packages_installed': [],
        'contract': {
            'storage': 'BF16 x/weights/loop hidden tape/output; FP32 recurrent+conv cache and dinitial',
            'accumulation': 'FP32 state/solve/adjoints and shared dW; selected WY dot mode explicit; BF16 dx/dweight returned to BF16 autograd leaves',
            'oracle': 'original independent per-sample native FP64 recurrence on identical stored values promoted to FP64; no hidden BF16 loop rounding in oracle',
            'baseline': 'real official FLA BF16 QKV/operators with BF16 shell projections and FP32 scalar work/cache',
            'oracle_limit': 'measures mixed-precision total drift, not an exact mixed-rounding oracle or independent proof of model structure',
            'precision_claim': 'error ratios are measurements; native is not assumed more accurate than FLA',
            'budgets': 'explicit initial engineering limits, independent of existing FP32 tests; no length-dependent widening',
            'finite_difference': 'not used across BF16 rounding discontinuities; VJP compared against real references',
            'fla_decode_vjp': 'real fused decode output/cache checked under no_grad; training gradients come from a separate full-sequence official chunk graph with identical inputs/initial cache/cotangents; native chained decode VJP remains checked',
        },
        'budgets': {prefix: {'atol': getattr(args, prefix+'_atol'), 'rtol': getattr(args, prefix+'_rtol')}
                    for prefix in ('bf16', 'bf16_grad', 'fla', 'fla_grad', 'schedule', 'schedule_grad')},
    }

    def save():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

    try:
        missing = [name for name in ('torch', 'fla') if importlib.util.find_spec(name) is None]
        if missing:
            raise ImportError('Missing installed dependencies: '+', '.join(missing)+'. Nothing installed.')
        import torch
        from shared_gdn.core import Config
        from .module import WeightCacheSession, native_forward, cache_shape, make_flat_parameters, load_extension
        from .fla_reference import fla_loop, fla_metadata, fla_precision_contract, unpack_parameters
        device = torch.device(args.device)
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU unavailable; no CPU fallback')
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('Selected CUDA device does not support BF16')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        load_extension()
        report['environment'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
            'fla': fla_metadata('bfloat16')}
        report['fla_precision_contract'] = fla_precision_contract('bfloat16')
    except Exception as error:
        report.update(status='unavailable', reason=str(error)); save()
        print('UNAVAILABLE: '+str(error), file=sys.stderr)
        return 2

    cfg = Config(dim=32, heads=2, key_dim=16, value_dim=24, loops=3, conv_size=4)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    gradient_keys = ('dx', 'dweight', 'dinitial')

    def fixtures(cc, batch, length, dtype, weak_decay=False):
        p = make_flat_parameters(cc, device=device, dtype=torch.float32, seed=args.seed).to(dtype)
        x = (torch.randn((batch, length, cc.dim), device=device, dtype=torch.float32,
                         generator=generator)*.3).to(dtype)
        state = torch.randn(cache_shape(cc, batch), device=device, dtype=torch.float32, generator=generator)*.02
        dy = (torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)*.03).to(dtype)
        ds = torch.randn(state.shape, device=device, dtype=torch.float32, generator=generator)*.01
        if weak_decay:
            weights = unpack_parameters(p, cc)
            weights['A_log'].fill_(-20)
            weights['beta_bias'].fill_(-20)
        return x, p, state, dy, ds

    def evaluate(kind, data, cc, *, precision='auto', recurrence='wy', tile=2,
                 window=32, stride=2, training=True, split=None, decode_prefix=None,
                 loss='both', overlap=False, cache_weights=False, prewarm_weights=False,
                 wy_precision=None, parallel_param_grads=None, wy_value_tile=None,
                 wy_tensor_warps=None, param_grad_rows=None, parallel_shell=None,
                 wy_tensor_backward=None, wy_tensor_boundary=None, wy_parallel_solve=None):
        x, p, state, dy, ds = data
        oracle = kind == 'oracle'
        dtype = torch.float64 if oracle else x.dtype
        xx = x.detach().to(dtype).clone().requires_grad_(training)
        pp = p.detach().to(dtype).clone().requires_grad_(training)
        initial = state.detach().to(torch.float64 if oracle else torch.float32).clone().requires_grad_(training)
        options = dict(matmul_precision='auto' if oracle else precision,
                       recurrence=recurrence if kind == 'native' else 'recurrent',
                       wy_chunk_size=16, gemm='cublas', allow_tf32=False,
                       wy_precision=(args.wy_precision if wy_precision is None else wy_precision) if kind == 'native' else 'fp32',
                       wy_core_precision=args.wy_core_precision if kind == 'native' else 'bf16x6',
                       parallel_param_grads=(args.parallel_param_grads if parallel_param_grads is None else parallel_param_grads) if kind == 'native' else False,
                       parallel_shell=(args.parallel_shell if parallel_shell is None else parallel_shell) if kind == 'native' else False,
                       wy_tensor_backward=(args.wy_tensor_backward if wy_tensor_backward is None else wy_tensor_backward) if kind == 'native' else False,
                       wy_tensor_boundary=(args.wy_tensor_boundary if wy_tensor_boundary is None else wy_tensor_boundary) if kind == 'native' else False,
                       wy_parallel_solve=(args.wy_parallel_solve if wy_parallel_solve is None else wy_parallel_solve) if kind == 'native' else False,
                       wy_value_tile=(args.wy_value_tile if wy_value_tile is None else wy_value_tile) if kind == 'native' else 0,
                       wy_tensor_warps=(args.wy_tensor_warps if wy_tensor_warps is None else wy_tensor_warps) if kind == 'native' else 1,
                       param_grad_rows=(args.param_grad_rows if param_grad_rows is None else param_grad_rows) if kind == 'native' else 256,
                       cache_weights=cache_weights, prewarm_weights=prewarm_weights,
                       overlap=overlap if kind == 'native' else False)
        context = nullcontext(None) if kind == 'fla' else WeightCacheSession(pp, **options)
        with context as session, torch.set_grad_enabled(training):
            def call(tokens, cache, decoding=False):
                if kind == 'fla':
                    # fused_recurrent has no backward. Preserve its inference
                    # outputs/cache and use a separate chunk graph below for VJP.
                    with torch.set_grad_enabled(training and decode_prefix is None):
                        return fla_loop(tokens, pp, cc, initial=cache, mode='decode' if decoding else 'chunk')
                if kind in ('oracle', 'serial') and tokens.shape[0]:
                    ys, caches = [], []
                    for sample in range(tokens.shape[0]):
                        y, final = native_forward(tokens[sample].contiguous(), pp, cc,
                            initial=cache[:, sample].contiguous(), window_size=1 if decoding else window,
                            state_stride=stride, session=session)
                        ys.append(y); caches.append(final)
                    return torch.stack(ys), torch.stack(caches, dim=1)
                return native_forward(tokens, pp, cc, initial=cache, batch_tile=tile,
                                      window_size=1 if decoding else window, state_stride=stride, session=session)

            if decode_prefix is not None:
                y, final = call(xx[:, :decode_prefix].contiguous(), initial)
                outputs, cache_steps = [y], [final]
                before = session.stats() if session is not None else None
                for token in xx[:, decode_prefix:].split(1, dim=1):
                    y, final = call(token.contiguous(), final, True)
                    outputs.append(y); cache_steps.append(final)
                y = torch.cat(outputs, dim=1)
                if session is not None:
                    assert session.stats()['wy_forward_calls'] == before['wy_forward_calls'], 'decode invoked WY'
            elif split is not None and kind == 'native':
                y0, carry = call(xx[:, :split].contiguous(), initial)
                y1, final = call(xx[:, split:].contiguous(), carry)
                y = torch.cat((y0, y1), dim=1)
            else:
                y, final = call(xx, initial)
            if not oracle:
                assert y.dtype == x.dtype, 'output storage dtype changed'
                assert final.dtype == torch.float32, 'cache was not FP32'
            result = {'outputs': y.detach(), 'cache': final.detach()}
            if decode_prefix is not None:
                result['decode_cache_steps'] = torch.stack([value.detach() for value in cache_steps])
            if training:
                grad_y, grad_final = y, final
                if kind == 'fla' and decode_prefix is not None:
                    grad_y, grad_final = fla_loop(xx, pp, cc, initial=initial, mode='chunk')
                if loss == 'terminal':
                    grads = torch.autograd.grad(grad_final, (xx, pp, initial), ds.to(grad_final.dtype))
                elif loss == 'output':
                    grads = torch.autograd.grad(grad_y, (xx, pp, initial), dy.to(grad_y.dtype))
                else:
                    grads = torch.autograd.grad((grad_y, grad_final), (xx, pp, initial), (dy.to(grad_y.dtype), ds.to(grad_final.dtype)))
                if not oracle:
                    assert grads[0].dtype == x.dtype and grads[1].dtype == p.dtype, 'leaf gradient dtype mismatch'
                    assert grads[2].dtype == torch.float32, 'state adjoint was not FP32'
                result.update(zip(gradient_keys, (value.detach() for value in grads)))
            stats = session.stats() if session is not None else None
            torch.cuda.synchronize()
        return result, stats

    def measure(actual, expected, prefix):
        result = {}
        for key, value in actual.items():
            budget = prefix+('_grad' if key in gradient_keys else '')
            result[key] = tensor_metrics(torch, value, expected[key],
                getattr(args, budget+'_atol'), getattr(args, budget+'_rtol'), label=key)
        return result

    def run(name, batch, length, *, cc=cfg, dtype=None, precision='auto', recurrence='wy',
            tile=2, window=32, stride=2, training=True, split=None, decode_prefix=None,
            loss='both', overlap=False, weak_decay=False):
        dtype = torch.bfloat16 if dtype is None else dtype
        row = {'name': name, 'configuration': asdict(cc), 'batch': batch, 'length': length,
               'storage_dtype': str(dtype), 'matmul_precision': precision, 'recurrence': recurrence,
               'batch_tile': tile, 'window_size': window, 'state_stride': stride,
               'training': training, 'loss': loss, 'overlap': overlap,
               'parallel_shell': args.parallel_shell, 'wy_precision': args.wy_precision, 'wy_core_precision': args.wy_core_precision,
               'wy_tensor_backward': args.wy_tensor_backward, 'wy_tensor_boundary': args.wy_tensor_boundary,
               'wy_parallel_solve': args.wy_parallel_solve, 'parallel_param_grads': args.parallel_param_grads,
               'wy_value_tile': args.wy_value_tile, 'wy_tensor_warps': args.wy_tensor_warps,
               'param_grad_rows': args.param_grad_rows,
               'fla_precision_contract': fla_precision_contract(dtype),
               'fla_gradient_path': ('chunk_full_sequence' if decode_prefix is not None else 'chunk') if training else None}
        report['gpu_execution_attempted'] = True
        start = time.perf_counter()
        try:
            data = fixtures(cc, batch, length, dtype, weak_decay)
            values = {}
            for kind in ('oracle', 'serial', 'native', 'fla'):
                values[kind], stats = evaluate(kind, data, cc, precision=precision,
                    recurrence=recurrence, tile=tile, window=window, stride=stride, training=training,
                    split=split, decode_prefix=decode_prefix, loss=loss, overlap=overlap)
                if stats is not None:
                    row[kind+'_stats'] = stats
            strict, row['strict_wy_serial_reduction_stats'] = evaluate('native', data, cc,
                precision=precision, recurrence=recurrence, tile=tile, window=window, stride=stride,
                training=training, split=split, decode_prefix=decode_prefix, loss=loss, overlap=overlap,
                wy_precision='fp32', parallel_param_grads=False, parallel_shell=False,
                wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False,
                wy_value_tile=0, wy_tensor_warps=1, param_grad_rows=256)
            report['gpu_executed'] = True
            native64 = measure(values['native'], values['oracle'], 'bf16')
            fla64 = measure(values['fla'], values['oracle'], 'bf16')
            peer = measure(values['native'], values['fla'], 'fla')
            serial = measure(values['native'], values['serial'], 'schedule')
            row.update(classify_accuracy(native64, peer, gate=args.accuracy_gate),
                       vs_fp64=native64, fla_vs_fp64=fla64, vs_official_fla=peer, vs_serial=serial)
            row['schedule_passed'] = all(value['valid'] and value['passed'] for value in serial.values())
            control = measure(values['native'], strict, 'schedule')
            row['vs_strict_wy_serial_reduction'] = control
            row['strict_control_passed'] = all(value['valid'] and value['passed'] for value in control.values())
            row['passed'] = row['passed'] and row['schedule_passed'] and row['strict_control_passed']
            actual_stats = row['native_stats']
            for counter in ('wy_tensor_gradient_calls', 'wy_tensor_boundary_forward_calls', 'wy_tensor_boundary_backward_calls', 'wy_parallel_solve_calls'):
                assert row['strict_wy_serial_reduction_stats'][counter] == 0
            for flag, counter, base in (
                (args.wy_tensor_backward, 'wy_tensor_gradient_calls', 'wy_backward_calls'),
                (args.wy_tensor_boundary, 'wy_tensor_boundary_forward_calls', 'wy_forward_calls'),
                (args.wy_tensor_boundary, 'wy_tensor_boundary_backward_calls', 'wy_backward_calls'),
                (args.wy_parallel_solve and not args.wy_tensor_boundary, 'wy_parallel_solve_calls', 'wy_backward_calls')):
                assert (actual_stats[counter] > 0) == (flag and actual_stats[base] > 0), actual_stats
            assert row['strict_wy_serial_reduction_stats']['wy_tensor_forward_calls'] == 0
            assert row['strict_wy_serial_reduction_stats']['param_reduction_calls'] == 0
            if args.wy_precision != 'fp32' and actual_stats['wy_forward_calls']:
                assert actual_stats['wy_tensor_forward_calls'] > 0, actual_stats
                if training:
                    assert actual_stats['wy_tensor_backward_calls'] > 0, actual_stats
            else:
                assert actual_stats['wy_tensor_forward_calls'] == 0, actual_stats
            active_batch = min(batch, tile) if tile else batch
            if (training and args.parallel_param_grads and split is None and
                    min(length, window) > 1 and active_batch*min(length, window) >= 512):
                assert actual_stats['param_reduction_calls'] > 0, actual_stats
            if not args.parallel_param_grads:
                assert actual_stats['param_reduction_calls'] == 0, actual_stats
            assert row['strict_wy_serial_reduction_stats']['parallel_shell_forward_launches'] == 0
            assert row['strict_wy_serial_reduction_stats']['parallel_shell_backward_launches'] == 0
            if not args.parallel_shell or length <= 1:
                assert actual_stats['parallel_shell_forward_launches'] == 0
                assert actual_stats['parallel_shell_backward_launches'] == 0
            elif split is None and decode_prefix is None and min(length, window) > 1:
                assert actual_stats['parallel_shell_forward_launches'] > 0
                if training:
                    assert actual_stats['parallel_shell_backward_launches'] > 0
            row['observed_native_error_over_fla'] = {}
            for key in native64:
                numerator = native64[key].get('max_abs')
                denominator = fla64[key].get('max_abs')
                row['observed_native_error_over_fla'][key] = numerator/denominator if denominator else None
            recurrent_size = cc.heads*cc.key_dim*cc.value_dim
            recurrent = values['native']['cache'][..., :recurrent_size]
            row['fp32_state_has_non_bf16_values'] = bool(torch.any(recurrent != recurrent.bfloat16().float()).item()) if recurrent.numel() else None
            if weak_decay:
                # Deliberately suppress state updates: losing initial FP32 bits
                # by a hidden BF16 cache cast must be detectable independently.
                error = (recurrent-data[2][..., :recurrent_size]).abs().max().item()
                row['weak_update_state_max_abs_change'] = error
                row['passed'] = row['passed'] and row['fp32_state_has_non_bf16_values'] and error < 2e-6
        except Exception as error:
            row.update(passed=False, error=str(error), traceback=traceback.format_exc())
        row['seconds'] = time.perf_counter()-start
        report['cases'].append(row); save()
        print(('PASS ' if row['passed'] else 'FAIL ')+name, flush=True)

    def run_odd_bf16_cache_policy():
        # An odd number of BF16 parameters is a valid allocation. Cache hints
        # must leave its final two bytes alone without changing model results.
        cc = Config(dim=33, heads=2, key_dim=16, value_dim=24, loops=2, conv_size=3)
        row = {'name': 'odd_bf16_cache_policy_prefill_decode_vjp',
               'configuration': asdict(cc), 'batch': 3, 'length': 35,
               'storage_dtype': str(torch.bfloat16), 'variants': {},
               'wy_value_tile': args.wy_value_tile, 'wy_tensor_warps': args.wy_tensor_warps,
               'param_grad_rows': args.param_grad_rows}
        report['gpu_execution_attempted'] = True
        start = time.perf_counter()
        try:
            data = fixtures(cc, 3, 35, torch.bfloat16)
            nbytes = data[1].numel()*data[1].element_size()
            assert data[1].numel() == 7397 and nbytes == 14794, 'regression fixture changed'
            reference, reference_dispatch = None, None
            for cache, prewarm in ((False, False), (True, False), (False, True), (True, True)):
                name = 'cache_%d_prewarm_%d' % (cache, prewarm)
                actual, stats = evaluate('native', data, cc, precision='bf16',
                    recurrence='wy', decode_prefix=33, cache_weights=cache,
                    prewarm_weights=prewarm)
                report['gpu_executed'] = True
                row['variants'][name] = {'session_stats': stats}
                assert stats['total_bytes'] == nbytes, stats
                assert stats['offset_bytes'] == 0, stats
                assert 0 <= stats['window_bytes'] <= nbytes-2, stats
                assert stats['window_bytes'] % 4 == 0 and not stats['full_coverage'], stats
                # The device-wide set-aside can be rounded up by CUDA. It is
                # capacity, not the bounded allocation/read window above.
                if stats['policy_active']:
                    assert cache and stats['persisting_bytes'] >= stats['window_bytes'] > 0, stats
                else:
                    assert stats['persisting_bytes'] == 0, stats
                if not cache:
                    assert not stats['policy_active'], stats
                warms = int(prewarm and stats['window_bytes'] > 0)
                assert stats['prewarm_launches'] == warms, stats
                assert stats['prewarmed_bytes'] == warms*stats['window_bytes'], stats
                dispatch = {key: stats[key] for key in
                    ('cublas_phase_calls', 'wy_forward_calls', 'wy_backward_calls')}
                assert dispatch['cublas_phase_calls'] > 0 and dispatch['wy_forward_calls'] > 0, stats
                if reference is None:
                    reference, reference_dispatch = actual, dispatch
                assert dispatch == reference_dispatch, 'cache flags changed compute dispatch'
                metrics = {key: exact_tensor_metrics(torch, value, reference[key], label=key)
                           for key, value in actual.items()}
                row['variants'][name]['vs_cache_disabled'] = metrics
                assert all(value['valid'] and value['passed'] for value in metrics.values()), metrics
            row['passed'] = True
        except Exception as error:
            row.update(passed=False, error=str(error), traceback=traceback.format_exc())
        row['seconds'] = time.perf_counter()-start
        report['cases'].append(row); save()
        print(('PASS ' if row['passed'] else 'FAIL ')+row['name'], flush=True)

    run_odd_bf16_cache_policy()

    for precision in ('auto', 'fp32', 'tf32', 'bf16'):
        for recurrence in ('recurrent', 'wy'):
            for batch in (1, 3):
                run('%s_%s_b%d' % (precision, recurrence, batch), batch, 67,
                    precision=precision, recurrence=recurrence, overlap=batch == 3)
        run(precision+'_decode_b16', 16, 73, precision=precision,
            training=False, decode_prefix=65, tile=5)
    run('empty_batch', 0, 9)
    run('empty_sequence', 3, 0)
    run('one_token_full_vjp_b16', 16, 1, tile=0)
    run('cross_call_cache_vjp', 3, 97, split=43, precision='bf16', overlap=True)
    run('terminal_cache_only_vjp', 3, 67, loss='terminal')
    run('output_only_vjp', 3, 67, loss='output')
    run('fp32_state_retains_initial_bits', 3, 65, training=False, weak_decay=True)
    run('fp32_storage_bf16_dot', 3, 67, dtype=torch.float32, precision='bf16')
    run('auto_wy_and_recurrent_tail', 3, 545, recurrence='auto', window=512, stride=3)
    run('unaligned_parameter_offsets', 3, 35,
        cc=Config(dim=33, heads=2, key_dim=16, value_dim=24, loops=2, conv_size=3), precision='bf16')
    run('bf16_odd_features_batch8_parallel_vjp', 8, 257, tile=0, window=256,
        cc=Config(dim=33, heads=2, key_dim=17, value_dim=25, loops=2, conv_size=3))
    run('bf16_batch8_prefill_decode_vjp', 8, 265, tile=0, window=256, decode_prefix=257)
    long_cfg = Config(dim=16, heads=1, key_dim=16, value_dim=16, loops=2, conv_size=4)
    if args.long_length:
        run('long_bf16_prefill', 2, args.long_length, cc=long_cfg, training=False,
            recurrence='auto', window=2048, tile=0)
    else:
        report.setdefault('explicitly_disabled', []).append('long_prefill')
    if args.backward_length:
        run('long_bf16_full_vjp', 2, args.backward_length, cc=long_cfg,
            precision='bf16', window=512, stride=3, tile=1, overlap=True)
    else:
        report.setdefault('explicitly_disabled', []).append('long_backward')
    report['cases_run'] = len(report['cases'])
    report['cases_failed'] = sum(not case['passed'] for case in report['cases'])
    report['status'] = ('failed' if report['cases_failed'] else
                        'passed_with_fla_mismatch' if any(case.get('fla_agreement_passed') is False for case in report['cases']) else 'passed')
    save()
    return 1 if report['cases_failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
