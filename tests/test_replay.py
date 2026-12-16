import pytest
import torch

from rocm_kernel_verifier.replay import verify_replay


def test_replay_passes_quiet_and_probe_in_order():
    calls = []
    padded = torch.tensor([9, 1, 2, 9], dtype=torch.uint8)

    def control():
        calls.append("control")
        return torch.tensor(3), padded[1:3]

    def probe():
        calls.append("probe")
        return [torch.tensor(3), torch.tensor([1, 2], dtype=torch.uint8)]

    assert verify_replay(control, probe, repeats=4) == {"status": "pass", "control_calls": 2, "attempts": 4}
    assert calls == ["control"] * 2 + ["probe"] * 4


def test_replay_synthetic_delayed_corruption_in_reused_packed_output():
    dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    storage = torch.tensor([1, 2, 3], dtype=torch.uint8)
    values = torch.tensor(4), storage.view(dtype)
    calls = []

    def probe():
        calls.append(1)
        if len(calls) == 3:
            storage[1] = 130
        return values

    assert verify_replay(lambda: values, probe, repeats=8) == {
        "status": "fail", "phase": "probe", "control_calls": 2, "attempts": 3,
        "component": 1, "reason": "byte mismatch", "byte_index": 1, "expected": 2, "actual": 130,
        "reason_code": "mismatch",
    }
    assert len(calls) == 3


def test_replay_mismatch_survives_unavailable_location(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("location unavailable")

    monkeypatch.setattr(torch.Tensor, "max", unavailable)
    report = verify_replay(lambda: torch.tensor(0), lambda: torch.tensor(1), repeats=1)
    assert (report["status"], report["phase"], report["reason"]) == ("fail", "probe", "byte mismatch")
    assert "byte_index" not in report and report["location_unavailable"] == "location unavailable"


def test_replay_abstains_when_probe_does_not_return_outputs():
    def unavailable():
        raise RuntimeError("probe unavailable")

    report = verify_replay(lambda: torch.tensor(0), unavailable, repeats=1)
    assert report == {"status": "abstain", "control_calls": 2, "attempts": 1, "phase": "probe",
                      "reason": "callback raised RuntimeError: probe unavailable", "reason_code": "candidate_exception"}


def test_replay_synthetic_control_drift_in_reused_output_abstains():
    storage = torch.tensor([5], dtype=torch.uint8)

    def control():
        return storage.add_(1)

    def probe():
        pytest.fail("unstable control must not call the probe")

    assert verify_replay(control, probe, repeats=1) == {
        "status": "abstain", "phase": "control", "control_calls": 2, "attempts": 0,
        "component": 0, "reason": "byte mismatch", "byte_index": 0, "expected": 6, "actual": 7,
        "reason_code": "invalid_model",
    }


@pytest.mark.parametrize("quiet,changed", [(0, -2**31), (0x7FC00000, 0x7FC00001)], ids=["signed-zero", "NaN-payload"])
def test_replay_synthetic_bitwise_difference(quiet, changed):
    bits = [torch.tensor([value], dtype=torch.int32) for value in (quiet, changed)]
    before, after = (t.view(torch.float32) for t in bits)
    expect, actual = (t.view(torch.uint8).tolist() for t in bits)
    offset = next(i for i, (a, b) in enumerate(zip(expect, actual)) if a != b)
    assert verify_replay(lambda: before, lambda: before, repeats=1)["status"] == "pass"
    assert verify_replay(lambda: before, lambda: after, repeats=1) == {
        "status": "fail", "phase": "probe", "control_calls": 2, "attempts": 1,
        "component": 0, "reason": "byte mismatch", "byte_index": offset,
        "expected": expect[offset], "actual": actual[offset], "reason_code": "mismatch",
    }


@pytest.mark.parametrize("case,reason", [
    ("count", "output count mismatch"), ("nested-list", "expected Tensor, got list"),
    ("dtype", "output shape/dtype/device/layout mismatch"), ("shape", "output shape/dtype/device/layout mismatch"),
    ("device", "output shape/dtype/device/layout mismatch"), ("layout", "output shape/dtype/device/layout mismatch"),
])
def test_replay_synthetic_structural_mismatch(case, reason):
    baseline = torch.ones(2, dtype=torch.uint8)
    outputs = {
        "count": [], "nested-list": [[baseline]], "dtype": baseline.to(torch.int8),
        "shape": baseline.view(1, 2), "device": baseline.to("meta"), "layout": baseline.to_sparse(),
    }
    report = verify_replay(lambda: baseline, lambda: outputs[case], repeats=3)
    assert (report["status"], report["phase"], report["control_calls"], report["attempts"], report["reason"]) == (
        "fail", "probe", 2, 1, reason,
    )
    if case != "count":
        assert report["component"] == 0
    if case != "nested-list":
        assert report["expected"] != report["actual"]


@pytest.mark.parametrize("control_output,reason", [
    ([], "expected at least one output tensor"), (torch.empty(0), "empty output tensor"),
    (torch.arange(4)[::2], "unsupported output representation for a byte view"),
])
def test_replay_empty_or_unsupported_control_abstains(control_output, reason):
    report = verify_replay(lambda: control_output, lambda: pytest.fail("probe called"), repeats=1)
    assert (report["status"], report["phase"], report["control_calls"], report["attempts"], report["reason"]) == (
        "abstain", "control", 1, 0, reason,
    )


@pytest.mark.parametrize("repeats", [0, -1, True, 1.0, None])
def test_replay_rejects_bad_repeat_bounds_without_calling(repeats):
    def unexpected():
        pytest.fail("invalid arguments must not call a closure")

    assert verify_replay(unexpected, unexpected, repeats=repeats) == {
        "status": "abstain", "control_calls": 0, "attempts": 0, "reason": "repeats must be a positive integer",
        "reason_code": "invalid_model",
    }
    assert verify_replay(unexpected, None, repeats=1) == {
        "status": "abstain", "control_calls": 0, "attempts": 0, "reason": "control and probe must be callable",
        "reason_code": "invalid_model",
    }
