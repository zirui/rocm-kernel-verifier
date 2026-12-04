"""Synthetic A/B controls; opting in requires a real, single visible gfx950."""

import os

import pytest
import torch

from rocm_kernel_verifier.correctness import compare_outputs, verify_reference
from rocm_kernel_verifier.pair import verify_pair
from rocm_kernel_verifier.probe import generate_probe
from rocm_kernel_verifier.replay import verify_replay

pytestmark = pytest.mark.skipif(os.getenv("RKV_ROCM_SMOKE") != "1", reason="set RKV_ROCM_SMOKE=1 on gfx950")


@pytest.fixture(scope="module")
def gpu():
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("smoke requires ROCm PyTorch and exactly one visible HIP device")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if arch.split(":")[0] != "gfx950":
        raise RuntimeError(f"expected gfx950, got {arch}")
    print(f"torch={torch.__version__} HIP={torch.version.hip} device=cuda:0 arch={arch}")
    yield torch.device("cuda:0")
    torch.cuda.synchronize(0)


@pytest.mark.parametrize("metric", ["allclose", "snr"])
def test_reference_on_gpu(gpu, metric):
    def inputs():
        return (torch.arange(1., 5., device=gpu),)

    opts = dict(atol=0, rtol=0, correctness_metric=metric, min_snr_db=40, expected_device=gpu)
    ref = lambda x: 2 * x
    good = verify_reference(lambda x: x + x, ref, inputs, **opts)
    bad = verify_reference(torch.zeros_like, ref, inputs, **opts)
    wrong_device = verify_reference(lambda x: (2 * x).cpu(), ref, inputs, **opts)
    assert wrong_device.status == "incorrect_device", wrong_device
    assert good.passed and bad.status == "incorrect_numerical", (good, bad)
    if metric == "snr":
        assert good.min_snr_db >= 40 > bad.min_snr_db


def test_tiny_fp64_signal_and_error_on_gpu(gpu):
    tiny = torch.tensor([1e-200], dtype=torch.float64, device=gpu)
    exact = compare_outputs(tiny, tiny, atol=0, rtol=0)
    assert exact.passed and abs(exact.min_snr_db - (-3880)) < 1e-8
    mismatch = compare_outputs(tiny, torch.zeros_like(tiny), atol=0, rtol=0, correctness_metric="snr", min_snr_db=40)
    assert mismatch.status == "incorrect_numerical" and mismatch.min_snr_db == -float("inf")


def test_generated_pair_on_gpu(gpu):
    pair, meta = generate_probe(lambda x: 2 * x, (torch.ones(4),), vary=[0], bounds={"y": 0}, replacement=3)
    assert meta["status"] == "generated", meta

    def double(x):
        assert x.device == gpu
        return x + x

    def stale_first_lane(x):
        y = double(x)
        y[0] = 2
        return y

    ok = verify_pair(pair, double, device="cuda")
    bad = verify_pair(pair, stale_first_lane, device="cuda")
    assert ok["status"] == "pass", ok
    assert (bad["status"], bad["check"]) == ("fail", "replacement_delta"), bad
    assert (bad["index"], bad["expected"], bad["actual"]) == ([0], 4., 0.), bad


def test_controlled_byte_replay_on_gpu(gpu):
    x = torch.tensor([42], device=gpu, dtype=torch.uint8)
    quiet = x.clone
    ok = verify_replay(quiet, lambda: x + 0, repeats=2)
    assert ok == {"status": "pass", "control_calls": 2, "attempts": 2}

    bad = verify_replay(quiet, lambda: x + 1, repeats=2)
    assert bad == dict(status="fail", phase="probe", reason="byte mismatch", control_calls=2, attempts=1,
                       component=0, byte_index=0, expected=42, actual=43)
    drift = verify_replay(lambda: x.add_(1), quiet, repeats=2)
    assert (drift["status"], drift["phase"], drift["reason"], drift["attempts"]) == (
        "abstain", "control", "byte mismatch", 0), drift
