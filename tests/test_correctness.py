import json
import math

import pytest
import torch

from rocm_kernel_verifier import dumps_report

from rocm_kernel_verifier.correctness import (
    INCORRECT_DTYPE,
    INCORRECT_NUMERICAL,
    INCORRECT_SHAPE,
    PASSED,
    compare_outputs,
)


def test_compare_outputs_passes_close_tensors():
    expected = torch.tensor([1.0, 2.0])
    actual = torch.tensor([1.0, 2.00001])
    result = compare_outputs(actual, expected, atol=1.0e-4, rtol=1.0e-4)
    assert result.status == PASSED


def test_compare_outputs_reports_exact_ratio_at_threshold():
    expected = torch.ones(61, 1024)
    actual = expected.clone()
    actual[0, 0] = 0
    threshold = (expected.numel() - 1) / expected.numel()
    result = compare_outputs(actual, expected, atol=0, rtol=0, required_matched_ratio=threshold)
    assert result.status == PASSED
    assert result.matched_ratio == threshold


def test_compare_outputs_reports_shape_mismatch():
    result = compare_outputs(torch.ones(2), torch.ones(2, 1), atol=1.0e-5, rtol=1.0e-5)
    assert result.status == INCORRECT_SHAPE


def test_compare_outputs_reports_dtype_mismatch():
    result = compare_outputs(
        torch.ones(2, dtype=torch.float32),
        torch.ones(2, dtype=torch.float64),
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    assert result.status == INCORRECT_DTYPE


def test_compare_outputs_reports_numerical_mismatch():
    result = compare_outputs(torch.tensor([10.0]), torch.tensor([1.0]), atol=1.0e-5, rtol=1.0e-5)
    assert result.status == INCORRECT_NUMERICAL


def test_verify_reference_and_independent_inputs():
    from rocm_kernel_verifier.correctness import verify_reference
    options = dict(atol=0, rtol=0, correctness_metric="snr", min_snr_db=40)
    inputs = lambda: (torch.tensor([1., 2.]),)
    assert verify_reference(lambda x: x.mul_(2), lambda x: x + x, inputs, **options).passed
    assert not verify_reference(lambda x: x, lambda x: x + x, inputs, **options).passed


def test_dedicated_copy_oracle_compares_nan_payloads_and_signed_zero():
    from examples.copy_oracle import check_copy
    x = torch.tensor([0, -32768, 0x7fc1], dtype=torch.int16).view(torch.bfloat16)
    assert check_copy(torch.clone, x).passed
    assert not check_copy(torch.abs, x).passed


def test_reference_must_be_finite_and_malformed_budgets_are_rejected():
    x = torch.ones(1)
    with pytest.raises(ValueError, match="finite real reference"):
        compare_outputs(x, x * float('nan'), atol=0, rtol=0)
    with pytest.raises(ValueError, match="invalid comparison"):
        compare_outputs(x, x, atol=float('inf'), rtol=0)
    huge = torch.tensor([2**60 + 1])
    with pytest.raises(ValueError, match="integer outside"):
        compare_outputs(huge, huge - 1, atol=0, rtol=0)


def test_snr_zero_reference_does_not_hide_tiny_error():
    zero = torch.zeros(1, dtype=torch.float64)
    opts = dict(atol=0, rtol=0, correctness_metric="snr", min_snr_db=40)
    assert compare_outputs(zero, zero, **opts).min_snr_db == float("inf")
    r = compare_outputs(zero + 1e-200, zero, **opts)
    assert r.status == INCORRECT_NUMERICAL and r.min_snr_db == -float("inf")


def test_allclose_tiny_exact_reference_has_finite_snr():
    tiny = torch.tensor([1e-200], dtype=torch.float64)
    result = compare_outputs(tiny, tiny, atol=0, rtol=0)
    assert result.passed and abs(result.min_snr_db - (-3880)) < 1e-8


def test_live_device_check_precedes_comparison():
    from rocm_kernel_verifier.correctness import verify_reference
    inputs = lambda: (torch.ones(2),)
    r = verify_reference(lambda x: (x, x.to("meta")), lambda x: (x, x), inputs,
                         expected_device="cpu", atol=0, rtol=0)
    assert r.status == "incorrect_device" and "output 1:" in r.message


def test_snr_minimum_applies_to_each_output_and_nonfinite_actual_fails():
    opts = dict(atol=0, rtol=0, correctness_metric="snr", min_snr_db=40)
    x = torch.ones(3)
    assert not compare_outputs((x, 2*x), (x, x), **opts).passed
    result = compare_outputs(x * float('nan'), x, **opts)
    assert not result.passed and result.metric == "snr"


def test_reference_witness_names_output_coordinate_and_element_budget():
    expected = torch.ones(2, 2)
    actual = expected.clone()
    actual[1, 0] = 3
    result = compare_outputs((expected, actual), (expected, expected), atol=0.25, rtol=0.25)
    assert result.reason_code == "mismatch"
    assert result.witness == dict(output_index=1, coordinate=[1, 0], actual=3, expected=1, budget=0.5)
    assert json.loads(dumps_report(result))["witness"] == result.witness
    # SNR can fail even when the representative coordinate is within element budget.
    snr = compare_outputs(actual, expected, atol=10, rtol=0, correctness_metric="snr", min_snr_db=40)
    assert not snr.passed and snr.witness["coordinate"] == [1, 0] and snr.witness["budget"] == 10


def test_strict_report_roundtrip_preserves_verdict_and_encodes_nonfinite_values():
    from rocm_kernel_verifier.protocol import check_protocol

    zero = torch.tensor(0.)
    good = compare_outputs(zero, zero, atol=0, rtol=0)
    bad = compare_outputs(torch.tensor(float('nan')), zero, atol=0, rtol=0)
    incomplete = check_protocol({'p': [('unknown', 'x')]}, {'x': ['p']}, {})
    assert incomplete['reason_code'] == 'unsupported_input'
    reports = good, bad, incomplete, {'nested': (float('-inf'), float('inf'), float('nan'))}
    data = [json.loads(dumps_report(report)) for report in reports]
    assert data[0]['status'] == 'passed' and data[0]['min_snr_db'] == 'inf'
    assert data[1]['status'] == 'incorrect_numerical'
    assert data[1]['witness'] == dict(output_index=0, coordinate=[], actual='nan', expected=0, budget=0)
    assert data[2]['status'] == 'incomplete' and data[3]['nested'] == ['-inf', 'inf', 'nan']
    assert math.isnan(bad.witness['actual'])


def test_reference_callback_exceptions_still_propagate():
    from rocm_kernel_verifier.correctness import verify_reference

    with pytest.raises(ZeroDivisionError):
        verify_reference(lambda x: 1 / 0, lambda x: x, lambda: (torch.ones(1),), atol=0, rtol=0)
