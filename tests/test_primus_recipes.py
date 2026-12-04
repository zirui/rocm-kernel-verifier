import json

import pytest
import torch

from examples.primus import ama354, dense, grouped, repro
from rocm_kernel_verifier.measured import compare_measured_pair


def test_grouped_prediction_matches_independent_products():
    lens = [2, 0, 1, 3, 3]
    a, w = grouped.operands(lens, 66, 8, "cpu")
    base, probe = grouped.prediction(lens, 66)
    for phase, gold in enumerate((base, probe)):
        w[3, -1, -1] = phase * grouped.Q
        actual = torch.cat([x.float() @ wg.float().T for x, wg in zip(a.split(lens), w)]).bfloat16()
        assert torch.equal(actual, gold)


def test_dense_fixture_matches_independent_products():
    for i in (0, 1):
        a, b, g, (da, db) = dense.fixture(torch.float16, i)
        assert torch.equal(g.double() @ b.double(), da)
        assert torch.equal(g.double().T @ a.double(), db)


def test_measured_pair_reports_spill_and_rejects_unobservable_edit():
    x, p = torch.zeros(2), torch.tensor([1., 0.])
    r = compare_measured_pair(x, p.flip([0]), x, p)
    assert r["errors"] == dict(base=0, probe=2, delta=2) and r["forbidden_changes"] == 1
    assert compare_measured_pair(x, x, x, x)["status"] == "abstain"
    with pytest.raises(ValueError, match="shape/dtype"):
        compare_measured_pair(x, p.double(), x, p)


def test_unexpected_signatures_and_bad_controls_are_not_reproductions():
    assert repro.classify(True, False, True) == ("historical_signature", 1)
    assert repro.classify(True, True, False) == ("no_witness", 0)
    assert repro.classify(True, False, False) == ("unexpected_numerical_signature", 2)
    assert repro.classify(False, False, True) == ("control_failed", 2)


def test_overlap_requires_passing_controls_real_bytes_and_event_overlap(capsys):
    ok = dict(status="pass", control_calls=2, attempts=2)
    bad = dict(status="fail", phase="probe", reason="byte mismatch", byte_index=7, component=0,
               actual=0, expected=1, control_calls=2, attempts=1)
    serial = dict(measured=2, positive=0)
    overlap = dict(measured=1, positive=1, last_ms=dict(intersection=0.2))
    for replies, expected, outcome in [
        ([(bad, None)], 2, "inconclusive"),
        ([(ok, None), (ok, serial), (bad, overlap)], 1, "controlled_overlap_mismatch"),
        ([(ok, None), (ok, serial), (bad, overlap | dict(last_ms=dict(intersection=0)))], 2, "inconclusive"),
        ([(ok, None), (ok, serial), (ok, dict(measured=2, positive=2))], 0, "right_censored_no_mismatch"),
    ]:
        it = iter(replies)
        assert ama354.replay("all", 2, lambda _: next(it)) == expected
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["outcome"] == outcome
