"""GPU accuracy diagnostics and explicit benchmark gates, without eager imports.

FLA agreement and native accuracy against an FP64 oracle are separate results.
Strict thresholds never depend on sequence length, tensor size, or observed errors.
Explicit FLA-comparable policy uses the measured official-baseline error at the
same element, with a fixed versioned factor; it never changes strict tolerances.
"""
from __future__ import annotations

import math


def validate_tolerances(atol, rtol):
    """Reject nonfinite budgets; positive atol keeps scaled errors well defined."""
    atol, rtol = float(atol), float(rtol)
    if not math.isfinite(atol) or atol <= 0:
        raise ValueError("atol must be finite and positive")
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    return atol, rtol


def _index(flat, shape):
    result = []
    for size in reversed(shape):
        result.append(flat % size)
        flat //= size
    return list(reversed(result))



def exact_tensor_metrics(torch, actual, reference, *, label=None, require_cuda=True):
    """Check exact finite values without using a tolerance or scaled error.

    Unlike tolerant oracle comparisons, exact invariance requires identical
    dtype as well as shape/device. torch.equal treats signed zeros as equal;
    this is numerical equality, not a raw-bit comparison. Diagnostics are
    JSON-safe even when subtracting two finite values would overflow FP64.
    """
    result = {"valid": False, "passed": False, "comparison": "exact_numeric",
              "actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
              "actual_dtype": str(actual.dtype), "reference_dtype": str(reference.dtype),
              "actual_device": str(actual.device), "reference_device": str(reference.device)}
    if label is not None:
        result["label"] = str(label)
    if actual.shape != reference.shape:
        result["error"] = "shape mismatch"
        return result
    if actual.device != reference.device:
        result["error"] = "device mismatch"
        return result
    if actual.dtype != reference.dtype:
        result["error"] = "dtype mismatch"
        return result
    if require_cuda and (not actual.is_cuda or not reference.is_cuda):
        result["error"] = "GPU comparison received a non-CUDA tensor"
        return result
    if not actual.is_floating_point() or not reference.is_floating_point():
        result["error"] = "comparison requires real floating-point tensors"
        return result
    a, b = actual.detach(), reference.detach()
    elements = a.numel()
    result["elements"] = elements
    finite_a, finite_b = torch.isfinite(a), torch.isfinite(b)
    if not bool(finite_a.all()) or not bool(finite_b.all()):
        result.update(error="nonfinite actual or reference",
                      nonfinite_actual_elements=elements-int(finite_a.sum().item()),
                      nonfinite_reference_elements=elements-int(finite_b.sum().item()))
        return result
    passed = bool(torch.equal(a, b))
    result.update(valid=True, passed=passed, elements_different=0,
                  fraction_different=0., first_difference=None)
    if not passed:
        different = a != b
        count = int(different.sum().item())
        # argmax is not supported for Boolean tensors on every backend.
        first = int(different.reshape(-1).double().argmax().item())
        av, bv = float(a.reshape(-1)[first].item()), float(b.reshape(-1)[first].item())
        delta = abs(av-bv)
        result.update(elements_different=count, fraction_different=count/elements,
                      first_difference={"flat_index": first, "index": _index(first, a.shape),
                                        "actual": av, "reference": bv,
                                        "abs_error": delta if math.isfinite(delta) else None})
    return result


def tensor_metrics(torch, actual, reference, atol, rtol, *, label=None, require_cuda=True):
    """Return diagnostics instead of raising for finite tolerance mismatches.

    Different real floating dtypes are allowed (in particular FP32 versus FP64).
    Inputs remain on their device and are converted to FP64 before subtraction;
    an FP64 oracle is never rounded to FP32. This diagnostic synchronizes for
    scalar reporting and belongs outside all benchmark timing ranges.

    ``valid`` rejects incompatible shape/device, nonfloating or nonfinite data,
    and arithmetic overflow in diagnostics. Invalid results contain JSON-safe
    error metadata, never NaN/Infinity. ``passed`` is strictly the elementwise
    condition abs(actual-reference) <= atol + rtol*abs(reference).
    """
    atol, rtol = validate_tolerances(atol, rtol)
    result = {"valid": False, "passed": False, "atol": atol, "rtol": rtol,
              "actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
              "actual_dtype": str(actual.dtype), "reference_dtype": str(reference.dtype),
              "actual_device": str(actual.device), "reference_device": str(reference.device),
              "relative_l2_denominator_floor": 1e-30}
    if label is not None:
        result["label"] = str(label)
    if actual.shape != reference.shape:
        result["error"] = "shape mismatch"
        return result
    if actual.device != reference.device:
        result["error"] = "device mismatch"
        return result
    if require_cuda and (not actual.is_cuda or not reference.is_cuda):
        result["error"] = "GPU comparison received a non-CUDA tensor"
        return result
    if not actual.is_floating_point() or not reference.is_floating_point():
        result["error"] = "comparison requires real floating-point tensors"
        return result
    a, b = actual.detach().double(), reference.detach().double()
    elements = a.numel()
    result["elements"] = elements
    finite_a, finite_b = torch.isfinite(a), torch.isfinite(b)
    if not bool(finite_a.all()) or not bool(finite_b.all()):
        result.update(error="nonfinite actual or reference",
                      nonfinite_actual_elements=elements-int(finite_a.sum().item()),
                      nonfinite_reference_elements=elements-int(finite_b.sum().item()))
        return result
    if not elements:
        result.update(valid=True, passed=True, max_abs=0., reference_max_abs=0.,
                      relative_l2=0., rms_error=0., max_scaled_error=0.,
                      elements_outside_tolerance=0, fraction_outside_tolerance=0.,
                      worst_scaled=None, worst_absolute=None)
        return result
    delta = (a-b).abs()
    allowed = atol+rtol*b.abs()
    if not bool(torch.isfinite(delta).all()) or not bool(torch.isfinite(allowed).all()):
        result["error"] = "overflow computing differences or allowed errors"
        return result
    scaled = delta/allowed
    if not bool(torch.isfinite(scaled).all()):
        result["error"] = "overflow computing scaled errors"
        return result
    violations = int((delta > allowed).sum().item())
    max_abs = float(delta.max().item())
    # Scale before norms/mean-square so large finite inputs do not overflow
    # merely because the intermediate reduction squares them.
    reference_max = float(b.abs().max().item())
    delta_unit = delta/(max_abs or 1.)
    reference_unit = b/(reference_max or 1.)
    delta_norm = float(torch.linalg.vector_norm(delta_unit).item())
    reference_norm = float(torch.linalg.vector_norm(reference_unit).item())
    if not max_abs:
        relative_l2 = 0.
    else:
        denominator, denominator_unit = reference_max, reference_norm
        if not reference_norm or reference_max < 1e-30/reference_norm:
            denominator, denominator_unit = 1e-30, 1.
        # frexp/ldexp avoids an overflowing intermediate quotient when the
        # complete relative norm is still representable in FP64.
        numerator_m, numerator_e = math.frexp(max_abs)
        denominator_m, denominator_e = math.frexp(denominator)
        try:
            relative_l2 = math.ldexp((numerator_m/denominator_m)*
                                    (delta_norm/denominator_unit), numerator_e-denominator_e)
        except OverflowError:
            relative_l2 = math.inf
    rms = max_abs*float(delta_unit.square().mean().sqrt().item())
    if not math.isfinite(relative_l2) or not math.isfinite(rms):
        result["error"] = "overflow computing norm diagnostics"
        return result

    flat_a, flat_b = a.reshape(-1), b.reshape(-1)
    flat_delta, flat_allowed, flat_scaled = delta.reshape(-1), allowed.reshape(-1), scaled.reshape(-1)

    def location(flat):
        return {"flat_index": flat, "index": _index(flat, a.shape),
                "actual": float(flat_a[flat].item()), "reference": float(flat_b[flat].item()),
                "abs_error": float(flat_delta[flat].item()),
                "allowed_abs_error": float(flat_allowed[flat].item()),
                "scaled_error": float(flat_scaled[flat].item())}

    result.update(valid=True, passed=violations == 0, max_abs=max_abs,
                  reference_max_abs=reference_max, relative_l2=relative_l2,
                  rms_error=rms, max_scaled_error=float(scaled.max().item()),
                  elements_outside_tolerance=violations,
                  fraction_outside_tolerance=violations/elements,
                  worst_scaled=location(int(flat_scaled.argmax().item())),
                  worst_absolute=location(int(flat_delta.argmax().item())))
    return result


def classify_accuracy(native_vs_fp64, native_vs_fla, *, gate="fp64"):
    """Classify flat name->metric mappings without modifying their thresholds.

    FP64 accuracy is always required. ``both`` additionally requires native/FLA
    agreement. Invalid comparisons in EITHER mapping always reject timing,
    including when FLA agreement itself is diagnostic under the FP64 gate.
    Empty/missing mappings do not pass by vacuous truth.
    """
    if gate not in ("fp64", "both"):
        raise ValueError("accuracy gate must be fp64 or both")
    invalid = []
    for source, values in (("native_vs_fp64", native_vs_fp64), ("native_vs_fla", native_vs_fla)):
        if not values:
            invalid.append(source+":missing comparisons")
        else:
            invalid.extend(source+":"+str(name) for name, metric in values.items()
                           if metric.get("valid") is not True)
    native_ok = bool(native_vs_fp64) and all(metric.get("valid") is True and metric.get("passed") is True
                                            for metric in native_vs_fp64.values())
    fla_ok = bool(native_vs_fla) and all(metric.get("valid") is True and metric.get("passed") is True
                                      for metric in native_vs_fla.values())
    passed = not invalid and native_ok and (gate == "fp64" or fla_ok)
    if invalid:
        status = "invalid_comparison"
    elif not native_ok:
        status = "native_accuracy_failed"
    elif not fla_ok:
        status = "passed_with_fla_mismatch" if passed else "fla_agreement_failed"
    else:
        status = "passed"
    return {"gate": gate, "valid": not invalid, "passed": passed, "status": status,
            "native_accuracy_passed": native_ok, "fla_agreement_passed": fla_ok,
            "invalid_comparisons": invalid,
            "failed_native_tensors": [str(name) for name, metric in (native_vs_fp64 or {}).items()
                                      if metric.get("valid") is not True or metric.get("passed") is not True],
            "failed_fla_tensors": [str(name) for name, metric in (native_vs_fla or {}).items()
                                   if metric.get("valid") is not True or metric.get("passed") is not True]}


FLA_COMPARABLE_VERSION = 1
FLA_ERROR_FACTOR = 1.10


def accuracy_policy_metadata(policy='strict'):
    """Versioned public contracts; the relative policy is always explicit."""
    if policy not in ('strict', 'fla_comparable'):
        raise ValueError('accuracy_policy must be strict or fla_comparable')
    if policy == 'strict':
        return {'name': policy, 'version': 1, 'contract': 'unchanged fixed FP64 and strict-control budgets'}
    return {'name': policy, 'version': FLA_COMPARABLE_VERSION,
            'fla_error_factor': FLA_ERROR_FACTOR,
            'elementwise': 'abs(native-oracle) <= max(atol+rtol*abs(oracle), 1.10*abs(official_fla-oracle))',
            'rmse': 'RMSE(native-oracle) <= max(RMS(atol+rtol*abs(oracle)), 1.10*RMSE(official_fla-oracle))',
            'scope': 'each tensor and each named parameter-gradient slice; corresponding elements only',
            'qualification': 'FLA-comparable, not a pass of the unchanged strict FP64 gate',
            'reference': 'actual installed official FLA on identical stored inputs, weights, caches and cotangents; same FP64 recurrent oracle'}


def fla_comparable_metrics(torch, actual, baseline, reference, atol, rtol, *, label=None, require_cuda=True):
    """Compare error to official FLA without globally inflating a tolerance.

    A baseline error only increases the envelope at that same element. An
    additional RMS constraint prevents distributing independent tail allowances
    across a whole tensor. Original strict native/FLA diagnostics are retained.
    This is an explicit alternative accuracy policy, not the old strict gate.
    """
    native = tensor_metrics(torch, actual, reference, atol, rtol, label=label, require_cuda=require_cuda)
    fla = tensor_metrics(torch, baseline, reference, atol, rtol, label=label, require_cuda=require_cuda)
    result = {'policy': 'fla_comparable', 'policy_version': FLA_COMPARABLE_VERSION,
              'fla_error_factor': FLA_ERROR_FACTOR, 'valid': False, 'passed': False,
              'strict_native_passed': native['passed'], 'strict_fla_passed': fla['passed'],
              'native_vs_fp64': native, 'fla_vs_fp64': fla}
    if label is not None: result['label'] = label
    if not native['valid'] or not fla['valid']:
        result['error'] = 'invalid native, official FLA, or FP64 reference comparison'
        return result
    if not actual.numel():
        result.update(valid=True, passed=True, elementwise_passed=True, rmse_passed=True,
                      max_scaled_error=0., elements_outside_envelope=0,
                      rms_error=0., allowed_rms_error=0., worst_scaled=None)
        return result
    a, f, ref = (value.detach().double() for value in (actual, baseline, reference))
    error, fla_error = (a-ref).abs(), (f-ref).abs()
    floor = float(atol)+float(rtol)*ref.abs()
    envelope = torch.maximum(floor, FLA_ERROR_FACTOR*fla_error)
    if not bool(torch.isfinite(envelope).all()):
        result['error'] = 'overflow computing FLA error envelope'
        return result
    scaled = error/envelope
    if not bool(torch.isfinite(scaled).all()):
        result['error'] = 'overflow computing FLA scaled error'
        return result
    max_floor = float(floor.max().item())
    rms_floor = max_floor*float((floor/max_floor).square().mean().sqrt().item())
    rms_limit = max(rms_floor, FLA_ERROR_FACTOR*fla['rms_error'])
    if not math.isfinite(rms_limit):
        result['error'] = 'overflow computing FLA RMS envelope'
        return result
    count = int((error > envelope).sum().item())
    worst = int(scaled.reshape(-1).argmax().item())
    location = {'flat_index': worst, 'index': _index(worst, a.shape),
                'actual': float(a.reshape(-1)[worst].item()),
                'official_fla': float(f.reshape(-1)[worst].item()),
                'reference': float(ref.reshape(-1)[worst].item()),
                'abs_error': float(error.reshape(-1)[worst].item()),
                'fla_abs_error': float(fla_error.reshape(-1)[worst].item()),
                'strict_allowed_abs_error': float(floor.reshape(-1)[worst].item()),
                'allowed_abs_error': float(envelope.reshape(-1)[worst].item())}
    rms_passed = native['rms_error'] <= rms_limit
    result.update(valid=True, passed=count == 0 and rms_passed,
                  elementwise_passed=count == 0, rmse_passed=rms_passed,
                  max_scaled_error=float(scaled.max().item()),
                  elements_outside_envelope=count, rms_error=native['rms_error'],
                  allowed_rms_error=rms_limit, strict_rms_floor=rms_floor,
                  fla_rms_error=fla['rms_error'], worst_scaled=location)
    return result


def fla_comparable_results(torch, actual, baseline, oracle, budgets, *, parameter_slices=None, require_cuda=True):
    """Full outputs/cache/VJP policy, optionally subdividing flat dparams."""
    if not actual or not baseline or not oracle or actual.keys() != baseline.keys() or actual.keys() != oracle.keys():
        return {'invalid_results': {'valid': False, 'passed': False, 'error': 'missing or mismatched result tensors'}}
    result = {}
    for key, value in actual.items():
        budget = budgets['gradient' if key in ('dx','dparams','dinitial') else 'forward']
        result[key] = fla_comparable_metrics(torch, value, baseline[key], oracle[key],
                                             **budget, label=key, require_cuda=require_cuda)
    if 'dparams' in actual and parameter_slices:
        count = actual['dparams'].numel()
        cursor = 0
        for name, start, end in parameter_slices:
            if start != cursor or not start < end <= count:
                result['invalid_parameter_slices'] = {'valid':False,'passed':False,'error':'parameter slices must exactly partition dparams'}
                return result
            result['dparams.'+name] = fla_comparable_metrics(torch,
                actual['dparams'][start:end], baseline['dparams'][start:end], oracle['dparams'][start:end],
                **budgets['gradient'], label='dparams.'+name, require_cuda=require_cuda)
            cursor = end
        if cursor != count:
            result['invalid_parameter_slices'] = {'valid':False,'passed':False,'error':'parameter slices do not cover dparams'}
    return result


def parameter_gradient_slices(cfg):
    """The parameter layout helper is pure Python and imports no FLA/torch."""
    from .fla_reference import parameter_shapes
    result, offset = [], 0
    for name, shape in parameter_shapes(cfg).items():
        size = math.prod(shape)
        result.append((name, offset, offset+size))
        offset += size
    return result
