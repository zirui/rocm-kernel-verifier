"""Optional read-only tests on historical measurements, not new GPU trials."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from examples.primus import ama354, dense, grouped, norm
from rocm_kernel_verifier.measured import compare_measured_pair

def capture(var):
    if not os.environ.get(var):
        pytest.skip(f"set {var} to the retained measurement")
    return Path(os.environ[var])


def read_tensor(path, digest, shape, dtype):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    size = 1
    for s in shape:
        size *= s
    return torch.from_file(str(path), size=size, dtype=dtype).reshape(shape)


@pytest.mark.parametrize("route", ["TRITON", "HIPBLASLT"])
def test_grouped_archive(route):
    path = capture("RKV_GROUPED_CAPTURE")
    manifest = (path / f"{route}.score.json").read_bytes()
    digest = {"TRITON": "716761bcec5f3f6c6ae6e0fbca3b6a39c5f2beda536fc0190a5e4f3f6b8f0d7d",
              "HIPBLASLT": "218fdaabb8387a61f50ad125b0fb7d424296fed4a25bf4410689081fdac08119"}
    assert hashlib.sha256(manifest).hexdigest() == digest[route]
    cases = json.loads(manifest)["cases"]
    actual = [read_tensor(path / f"{route}.{p}.candidate.bf16", cases[p]["candidate_sha256"], (2048, 7168), torch.bfloat16)
              for p in ("base", "probe")]
    r = compare_measured_pair(*actual, *grouped.prediction(grouped.LENGTHS, 7168))
    assert r["errors"] == (dict(base=0, probe=0, delta=0) if route == "TRITON" else dict(base=3842, probe=3848, delta=6))
    if route == "HIPBLASLT":
        assert compare_measured_pair(*actual, *grouped.prediction(grouped.LENGTHS, 7168, compact=True))["status"] == "pass"


@pytest.mark.parametrize("case,dtype,hybrid", [(281, torch.bfloat16, False), (283, torch.bfloat16, True),
                                               (287, torch.float16, False), (289, torch.float16, True)])
def test_dense_archive(case, dtype, hybrid):
    path = capture("RKV_DENSE_CAPTURE") / f"case-{case}"
    for j, (role, count) in enumerate((("dA", 1024), ("dB", 2048))):
        actual, ref = [], []
        for i, phase in enumerate(("base", "probe")):
            m = json.loads((path / f"{phase}-external.json").read_text())[role]
            actual.append(read_tensor(path / m["file"], m["sha256"], m["shape"], dtype))
            ref.append(dense.fixture(dtype, i)[3][j])
        r = compare_measured_pair(*actual, *ref)
        assert all(v == (count if hybrid else 0) for v in r["errors"].values())
        assert all(int(v.isnan().sum()) == (count if hybrid else 0) for v in actual)


def test_norm_sign_control_archive():
    path = capture("RKV_NORM_CAPTURE")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "c56243236aade9edb3edc9b7e62d46f072268ba441a92fc7e1d7cea5fb5495db"
    before, after = torch.load(path, weights_only=True, map_location="cpu")
    gold = torch.zeros(256, 256)
    gold[:, ::16] = 4
    probe = gold.clone()
    probe[32, ::16] *= -1
    decoded = []
    for p in (before, after):
        data, scale = p["packed"].view(torch.float4_e2m1fn_x2), p["scale"].view(torch.float8_e8m0fnu)
        values, _ = norm.decode(data, scale, torch.device("cpu"))
        assert torch.equal(values, p["actual"])
        decoded.append(values)
    r = compare_measured_pair(*decoded, gold, probe)
    assert r["errors"] == dict(base=0, probe=16, delta=16)
    assert r["first"]["probe"] == dict(index=[32, 0], actual=4., expected=-4.)


def test_ama_archived_phase_verdicts(capsys):
    # The retained artifact has first-byte witnesses, not full output buffers.
    # Exercise phase arbitration on recorded reports; do not synthesize tensor replays.
    raw = capture("RKV_AMA_RECEIPT").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "f5a08e0c513ba66872eaafa7244cc223c49c8317021de76211c3e2367792886e"
    trials = json.loads(raw)["trial_results"]
    for trial, attempt in zip(trials, (685, 762), strict=True):
        records = {r["phase"]: (r["yakk"], r["timing"]) for r in trial["results"]}
        assert ama354.replay("all", 2048, records.__getitem__) == 1
        result = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert result["outcome"] == "controlled_overlap_mismatch" and result["yakk"]["attempts"] == attempt
