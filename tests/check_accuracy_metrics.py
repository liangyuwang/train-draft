#!/usr/bin/env python3
"""Stdlib unit tests for diagnostic arithmetic and accuracy-gate decisions.

The small tensor adapter below executes the REAL diagnostic helper on Python
numbers. Its CUDA-shaped metadata only exercises validation branches; no torch,
FLA, CUDA device, kernel or numerical benchmark is run or simulated here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared_gdn_cuda.torch.accuracy_metrics import (classify_accuracy, exact_tensor_metrics, tensor_metrics,
                                                   validate_tolerances, fla_comparable_metrics, fla_comparable_results,
                                                   accuracy_policy_metadata)


class Tensor:
    def __init__(self, values, shape=None, *, dtype='torch.float32', device='cuda:0', floating=True):
        self.values = list(values)
        self.shape = tuple(shape) if shape is not None else (len(self.values),)
        if math.prod(self.shape) != len(self.values):
            raise ValueError('bad test adapter shape')
        self.dtype, self.device, self.floating = dtype, device, floating
        self.is_cuda = device.startswith('cuda:')

    def is_floating_point(self):
        return self.floating

    def detach(self):
        return self

    def double(self):
        return Tensor(self.values, self.shape, dtype='torch.float64', device=self.device)

    def numel(self):
        return len(self.values)

    def _new(self, values, shape=None):
        return Tensor(values, self.shape if shape is None else shape, dtype=self.dtype, device=self.device)

    def _binary(self, other, operation):
        right = other.values if isinstance(other, Tensor) else [other]*len(self.values)
        if len(right) != len(self.values):
            raise ValueError('test adapter does not broadcast tensors')
        return self._new(operation(a, b) for a, b in zip(self.values, right))

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a-b)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a+b)

    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a*b)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a/b)

    def __gt__(self, other):
        return self._binary(other, lambda a, b: a>b)

    def __ne__(self, other):
        return self._binary(other, lambda a, b: a != b)

    def abs(self):
        return self._new(abs(x) for x in self.values)

    def square(self):
        return self._new(x*x for x in self.values)

    def sqrt(self):
        return self._new(math.sqrt(x) for x in self.values)

    def sum(self):
        return self._new([sum(self.values)], ())

    def max(self):
        return self._new([max(self.values)], ())

    def mean(self):
        return self._new([sum(self.values)/len(self.values)], ())

    def all(self):
        return all(self.values)

    def sort(self):
        return types.SimpleNamespace(values=self._new(sorted(self.values)))

    def argmax(self):
        return self._new([max(range(len(self.values)), key=self.values.__getitem__)], ())

    def reshape(self, *shape):
        return self._new(self.values, (len(self.values),) if shape == (-1,) else shape)

    def __getitem__(self, item):
        if isinstance(item,slice):
            values=self.values[item]
            return self._new(values,(len(values),))
        return self._new([self.values[item]], ())

    def item(self):
        if len(self.values) != 1:
            raise ValueError('item requires scalar')
        return self.values[0]


TORCH = types.SimpleNamespace(
    maximum=lambda a, b: a._binary(b,max),
    equal=lambda a, b: a.shape == b.shape and a.values == b.values,
    isfinite=lambda tensor: tensor._new(math.isfinite(x) for x in tensor.values),
    linalg=types.SimpleNamespace(vector_norm=lambda tensor: tensor._new([math.hypot(*tensor.values)], ())))


def measure(actual, reference, atol=.125, rtol=0., **kwargs):
    a = actual if isinstance(actual, Tensor) else Tensor(actual)
    b = reference if isinstance(reference, Tensor) else Tensor(reference, dtype='torch.float64')
    result = tensor_metrics(TORCH, a, b, atol, rtol, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


class FLADistributionTests(unittest.TestCase):
    def compare(self,actual,baseline,reference=None,atol=.01,rtol=0.):
        reference=[0.]*len(actual) if reference is None else reference
        result=fla_comparable_metrics(TORCH,Tensor(actual),Tensor(baseline),Tensor(reference),atol,rtol,
                                      policy='fla_distribution')
        json.dumps(result,allow_nan=False)
        return result

    def test_explicit_policy_preserves_old_contract(self):
        old=accuracy_policy_metadata('fla_comparable')
        new=accuracy_policy_metadata('fla_distribution')
        self.assertEqual(old['version'],1);self.assertEqual(new['version'],1)
        self.assertIn('each normalized',new['distribution_gate'])
        self.assertNotEqual(old['name'],new['name'])

    def test_crossing_roundoff_can_pass_without_relabeling_pointwise(self):
        result=self.compare([.13,.01],[.029,.20],atol=.03)
        self.assertTrue(result['passed'])
        self.assertFalse(result['strict_native_passed'])
        self.assertFalse(result['pointwise_policy_passed'])
        self.assertEqual(result['elements_outside_envelope'],1)
        self.assertEqual(result['worst_scaled']['index'],[0])
        self.assertTrue(all(v['passed'] for v in result['distribution_checks'].values()))

    def test_permutation_is_distribution_invariant_but_diagnostic_retained(self):
        result=self.compare([.1,.2,.3],[.3,.2,.1])
        self.assertTrue(result['passed']);self.assertFalse(result['pointwise_policy_passed'])
        self.assertEqual(result['distribution_checks']['max']['native'],30.)

    def test_maximum_rejects_sparse_spike_despite_smaller_rmse(self):
        result=self.compare([.5]+[0.]*99,[.1]*100)
        self.assertTrue(result['distribution_checks']['absolute_rmse']['passed'])
        self.assertFalse(result['passed'])
        self.assertIn('max',result['failed_distribution_checks'])

    def test_quantiles_reject_widespread_error_despite_better_max_and_rms(self):
        result=self.compare([.02]*1000,[0.]*990+[1.]*10)
        self.assertTrue(result['distribution_checks']['absolute_rmse']['passed'])
        self.assertTrue(result['distribution_checks']['absolute_max']['passed'])
        self.assertFalse(result['distribution_checks']['p90']['passed'])
        self.assertFalse(result['passed'])

    def test_normalization_protects_small_reference_values(self):
        result=self.compare([1000.,.1],[1000.,0.],[1000.,0.],atol=.03,rtol=.1)
        self.assertTrue(result['distribution_checks']['absolute_max']['passed'])
        self.assertFalse(result['distribution_checks']['max']['passed'])
        self.assertFalse(result['passed'])

    def test_parameter_groups_cannot_hide_behind_other_group(self):
        actual={'dparams':Tensor([.02,.02]+[0.]*998)}
        baseline={'dparams':Tensor([0.,0.]+[1.]*998)}
        reference={'dparams':Tensor([0.]*1000)}
        budgets={'gradient':{'atol':.01,'rtol':0.},'forward':{'atol':.01,'rtol':0.}}
        result=fla_comparable_results(TORCH,actual,baseline,reference,budgets,
            parameter_slices=[('small',0,2),('large',2,1000)],policy='fla_distribution')
        self.assertTrue(result['dparams']['passed'])
        self.assertFalse(result['dparams.small']['passed'])

    def test_empty_singleton_and_nearest_rank(self):
        self.assertTrue(self.compare([],[])['passed'])
        self.assertFalse(self.compare([.011],[0.])['passed'])
        result=self.compare([.01,.02,.03,.04],[.01,.02,.03,.04])
        self.assertEqual(result['distribution_checks']['p50']['native'],2.)
        self.assertEqual(result['distribution_checks']['p999']['native'],4.)

    def test_nonfinite_and_invalid_shapes_are_rejected(self):
        self.assertFalse(self.compare([float('nan')],[0.])['valid'])
        self.assertFalse(self.compare([0.,0.],[0.])['valid'])
        self.assertFalse(self.compare([1e308],[-1e308],reference=[1e308])['valid'])


class FLAComparableTests(unittest.TestCase):
    def compare(self,actual,baseline,reference=None,atol=.01,rtol=0.):
        reference=[0.]*len(actual) if reference is None else reference
        values=[v if isinstance(v,Tensor) else Tensor(v) for v in (actual,baseline,reference)]
        result=fla_comparable_metrics(TORCH,*values,atol,rtol)
        json.dumps(result,allow_nan=False)
        return result

    def test_policy_is_explicit_versioned_and_unknown_rejected(self):
        self.assertEqual(accuracy_policy_metadata()['name'],'strict')
        self.assertEqual(accuracy_policy_metadata('fla_comparable')['fla_error_factor'],1.10)
        with self.assertRaises(ValueError): accuracy_policy_metadata('loose')

    def test_comparable_error_does_not_relabel_strict_failure(self):
        result=self.compare([1.09,0.],[1.,0.])
        self.assertTrue(result['passed'])
        self.assertFalse(result['strict_native_passed'])
        self.assertFalse(result['strict_fla_passed'])
        self.assertFalse(self.compare([1.11,0.],[1.,0.])['passed'])

    def test_fla_outlier_cannot_raise_another_elements_allowance(self):
        result=self.compare([0.,.02],[100.,0.])
        self.assertFalse(result['passed'])
        self.assertEqual(result['elements_outside_envelope'],1)
        self.assertEqual(result['worst_scaled']['flat_index'],1)
        self.assertEqual(result['worst_scaled']['allowed_abs_error'],.01)

    def test_fla_cancellation_uses_existing_absolute_floor(self):
        self.assertTrue(self.compare([.009],[0.])['passed'])
        self.assertFalse(self.compare([.011],[0.])['passed'])

    def test_rms_gate_is_independent_of_pointwise_envelope(self):
        result=self.compare([1.1,.5],[1.,0.],atol=.5)
        self.assertTrue(result['elementwise_passed'])
        self.assertFalse(result['rmse_passed'])
        self.assertFalse(result['passed'])

    def test_named_parameter_groups_cannot_hide_behind_large_matrices(self):
        actual={'dparams':Tensor([0.,0.,.55,.5])}
        baseline={'dparams':Tensor([100.,100.,.5,0.])}
        oracle={'dparams':Tensor([0.,0.,0.,0.])}
        budgets={'forward':dict(atol=.5,rtol=0.),'gradient':dict(atol=.5,rtol=0.)}
        result=fla_comparable_results(TORCH,actual,baseline,oracle,budgets,
            parameter_slices=[('matrix',0,2),('gate',2,4)])
        self.assertTrue(result['dparams']['passed'])
        self.assertFalse(result['dparams.gate']['passed'])
        bad=fla_comparable_results(TORCH,actual,baseline,oracle,budgets,
            parameter_slices=[('missing_prefix',1,4)])
        self.assertFalse(bad['invalid_parameter_slices']['valid'])

    def test_missing_shape_nonfinite_and_overflow_fail_closed(self):
        for bad in ([float('nan')],[float('inf')]):
            self.assertFalse(self.compare([0.],bad)['valid'])
            self.assertFalse(self.compare(bad,[0.])['valid'])
        self.assertFalse(self.compare([0.],[0.,1.])['valid'])
        self.assertFalse(self.compare([0.],[1.7e308])['valid'])
        result=fla_comparable_results(TORCH,{}, {}, {}, {})
        self.assertFalse(result['invalid_results']['passed'])

    def test_fp64_not_rounded_to_bf16_and_empty_is_defined(self):
        ref=[1.+2**-20]
        result=self.compare([1.],[1.],reference=ref,atol=1e-9)
        self.assertGreater(result['native_vs_fp64']['max_abs'],0)
        self.assertTrue(result['passed'])
        self.assertTrue(self.compare([],[])['passed'])


class ExactMetricTests(unittest.TestCase):
    def exact(self, actual, reference, **kwargs):
        a = actual if isinstance(actual, Tensor) else Tensor(actual)
        b = reference if isinstance(reference, Tensor) else Tensor(reference)
        result = exact_tensor_metrics(TORCH, a, b, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_identical_bf16_is_exact_without_atol(self):
        a = Tensor([1., .5, -2.], dtype='torch.bfloat16')
        result = self.exact(a, Tensor(a.values, dtype='torch.bfloat16'), label='cache_invariance')
        self.assertTrue(result['valid'] and result['passed'])
        self.assertEqual(result['elements_different'], 0)
        self.assertEqual(result['comparison'], 'exact_numeric')
        self.assertNotIn('atol', result)
        self.assertEqual(result['label'], 'cache_invariance')

    def test_any_nonzero_difference_fails_without_a_floor(self):
        result = self.exact([0., 1e-310], [0., 0.])
        self.assertTrue(result['valid'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['elements_different'], 1)
        self.assertEqual(result['fraction_different'], .5)
        self.assertEqual(result['first_difference']['flat_index'], 1)
        self.assertEqual(result['first_difference']['abs_error'], 1e-310)

    def test_dtype_shape_and_device_must_match(self):
        for other, message in ((Tensor([1.], dtype='torch.float64'), 'dtype mismatch'),
                               (Tensor([1.], (1, 1)), 'shape mismatch'),
                               (Tensor([1.], device='cuda:1'), 'device mismatch')):
            with self.subTest(message=message):
                result = self.exact(Tensor([1.]), other)
                self.assertFalse(result['valid'] or result['passed'])
                self.assertEqual(result['error'], message)

    def test_nonfinite_equal_inputs_are_invalid(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                result = self.exact([bad], [bad])
                self.assertFalse(result['valid'] or result['passed'])
                self.assertEqual(result['nonfinite_actual_elements'], 1)
                self.assertEqual(result['nonfinite_reference_elements'], 1)

    def test_empty_scalar_and_signed_zero(self):
        for a, b in ((Tensor([], (0, 3)), Tensor([], (0, 3))),
                     (Tensor([2.], ()), Tensor([2.], ())),
                     ([-0.], [0.])):
            self.assertTrue(self.exact(a, b)['passed'])
        result = self.exact(Tensor([1.], ()), Tensor([2.], ()))
        self.assertEqual(result['first_difference']['index'], [])

    def test_no_cuda_and_nonfloating_are_rejected(self):
        a, b = Tensor([1.], device='cpu'), Tensor([1.], device='cpu')
        self.assertFalse(self.exact(a, b)['valid'])
        self.assertTrue(self.exact(a, b, require_cuda=False)['passed'])
        for dtype in ('torch.int32', 'torch.complex64'):
            a = Tensor([1.], dtype=dtype, floating=False)
            self.assertFalse(self.exact(a, a)['valid'])

    def test_extreme_finite_difference_is_json_safe(self):
        result = self.exact([1e308], [-1e308])
        self.assertTrue(result['valid'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['elements_different'], 1)
        self.assertIsNone(result['first_difference']['abs_error'])


class MetricTests(unittest.TestCase):
    def test_exact_threshold_is_inclusive(self):
        result = measure([1.125], [1.])
        self.assertTrue(result['passed'])
        self.assertEqual(result['max_scaled_error'], 1.)

    def test_one_ulp_above_threshold_fails(self):
        result = measure([math.nextafter(1.125, math.inf)], [1.])
        self.assertFalse(result['passed'])
        self.assertEqual(result['elements_outside_tolerance'], 1)

    def test_reference_not_actual_sets_relative_scale(self):
        result = measure([2.], [1.], atol=.25, rtol=.5)
        self.assertFalse(result['passed'])
        self.assertEqual(result['worst_scaled']['allowed_abs_error'], .75)

    def test_near_zero_reference_uses_absolute_floor(self):
        result = measure([.25], [0.], atol=.125, rtol=100.)
        self.assertFalse(result['passed'])
        self.assertEqual(result['max_scaled_error'], 2.)
        self.assertAlmostEqual(result['relative_l2']/2.5e29, 1.)

    def test_2048_single_tail_outlier_is_reported(self):
        actual = [0.]*2048; actual[-1] = .25
        result = measure(Tensor(actual, (32, 64)), Tensor([0.]*2048, (32, 64)))
        self.assertFalse(result['passed'])
        self.assertEqual(result['elements_outside_tolerance'], 1)
        self.assertEqual(result['fraction_outside_tolerance'], 1/2048)
        self.assertEqual(result['worst_scaled']['index'], [31, 63])
        self.assertEqual(result['worst_scaled']['flat_index'], 2047)
        self.assertEqual(result['worst_scaled']['reference'], 0.)
        self.assertEqual(result['worst_scaled']['actual'], .25)

    def test_max_absolute_and_scaled_can_differ(self):
        result = measure([100.25, .125], [100., 0.], atol=.0625, rtol=.01)
        self.assertEqual(result['worst_absolute']['flat_index'], 0)
        self.assertEqual(result['worst_scaled']['flat_index'], 1)

    def test_fp64_oracle_not_rounded_to_float32(self):
        step = 2**-40
        result = measure([1.], [1.+step], atol=step/2)
        self.assertFalse(result['passed'])
        self.assertEqual(result['max_abs'], step)
        self.assertEqual(result['actual_dtype'], 'torch.float32')
        self.assertEqual(result['reference_dtype'], 'torch.float64')

    def test_empty_tensors(self):
        result = measure(Tensor([], (0, 3)), Tensor([], (0, 3)))
        self.assertTrue(result['valid'] and result['passed'])
        self.assertIsNone(result['worst_scaled'])
        self.assertEqual(result['elements'], 0)

    def test_scalar_index(self):
        result = measure(Tensor([1.], ()), Tensor([0.], ()))
        self.assertEqual(result['worst_scaled']['index'], [])

    def test_shape_mismatch(self):
        result = measure(Tensor([0., 1.], (2,)), Tensor([0., 1.], (1, 2)))
        self.assertFalse(result['valid'])
        self.assertEqual(result['error'], 'shape mismatch')

    def test_same_shape_different_device(self):
        result = measure(Tensor([1.]), Tensor([1.], device='cuda:1'))
        self.assertFalse(result['valid'])
        self.assertEqual(result['error'], 'device mismatch')

    def test_non_cuda_rejected_by_default(self):
        result = measure(Tensor([1.], device='cpu'), Tensor([1.], device='cpu'))
        self.assertFalse(result['valid'])
        self.assertTrue(measure(Tensor([1.], device='cpu'), Tensor([1.], device='cpu'), require_cuda=False)['passed'])

    def test_integer_and_complex_rejected(self):
        for dtype in ('torch.int32', 'torch.complex64'):
            with self.subTest(dtype=dtype):
                result = measure(Tensor([1.], dtype=dtype, floating=False), [1.])
                self.assertFalse(result['valid'])

    def test_nonfinite_data_is_json_safe_failure(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                result = measure([bad, 1.], [0., bad])
                self.assertFalse(result['valid'])
                self.assertEqual(result['nonfinite_actual_elements'], 1)
                self.assertEqual(result['nonfinite_reference_elements'], 1)

    def test_large_finite_values_do_not_overflow_norm(self):
        result = measure([1e200, 1e200], [1e200, 0.], atol=1e200)
        self.assertTrue(result['valid'] and result['passed'])
        self.assertAlmostEqual(result['relative_l2'], 1.)
        self.assertAlmostEqual(result['rms_error']/1e200, math.sqrt(.5))

    def test_subnormal_differences_are_not_misscaled(self):
        result = measure([1e-310], [0.], atol=1e-310)
        self.assertTrue(result['valid'] and result['passed'])
        self.assertEqual(result['rms_error'], 1e-310)

    def test_actual_difference_overflow_is_safe_failure(self):
        result = measure([1e308], [-1e308], atol=1.)
        self.assertFalse(result['valid'])
        self.assertIn('overflow', result['error'])

    def test_tolerance_validation(self):
        self.assertEqual(validate_tolerances(1., 0.), (1., 0.))
        for atol, rtol in ((0., 0.), (-1., 0.), (math.nan, 0.), (math.inf, 0.),
                           (1., -1.), (1., math.nan), (1., math.inf)):
            with self.subTest(atol=atol, rtol=rtol), self.assertRaises(ValueError):
                validate_tolerances(atol, rtol)


class GateTests(unittest.TestCase):
    good = {'output': {'valid': True, 'passed': True}}
    bad = {'output': {'valid': True, 'passed': False}}
    invalid = {'output': {'valid': False, 'passed': False}}

    def test_matching_results_pass_both_modes(self):
        for gate in ('fp64', 'both'):
            result = classify_accuracy(self.good, self.good, gate=gate)
            self.assertTrue(result['passed'])
            self.assertEqual(result['status'], 'passed')

    def test_fla_tail_can_pass_fp64_gate_without_changing_fla_verdict(self):
        result = classify_accuracy(self.good, self.bad)
        self.assertTrue(result['passed'] and result['native_accuracy_passed'])
        self.assertFalse(result['fla_agreement_passed'])
        self.assertEqual(result['failed_fla_tensors'], ['output'])
        self.assertEqual(result['status'], 'passed_with_fla_mismatch')

    def test_strict_both_gate_rejects_fla_tail(self):
        result = classify_accuracy(self.good, self.bad, gate='both')
        self.assertFalse(result['passed'])
        self.assertEqual(result['status'], 'fla_agreement_failed')

    def test_matching_wrong_native_and_fla_do_not_pass(self):
        result = classify_accuracy(self.bad, self.good)
        self.assertFalse(result['passed'])
        self.assertEqual(result['status'], 'native_accuracy_failed')

    def test_invalid_fla_still_blocks_fp64_gate(self):
        result = classify_accuracy(self.good, self.invalid)
        self.assertFalse(result['passed'] or result['valid'])
        self.assertEqual(result['status'], 'invalid_comparison')

    def test_invalid_native_blocks_both_gates(self):
        for gate in ('fp64', 'both'):
            self.assertFalse(classify_accuracy(self.invalid, self.good, gate=gate)['passed'])

    def test_missing_comparisons_are_not_vacuous_pass(self):
        for left, right in (({}, self.good), (self.good, {}), (None, None)):
            result = classify_accuracy(left, right)
            self.assertFalse(result['passed'] or result['valid'])

    def test_unknown_and_fla_only_gate_rejected(self):
        for gate in ('fla', 'none', ''):
            with self.assertRaises(ValueError):
                classify_accuracy(self.good, self.good, gate=gate)


if __name__ == '__main__':
    print('Host diagnostic/policy unit tests only; no torch/FLA/GPU execution.', flush=True)
    unittest.main()
