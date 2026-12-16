import pytest
import torch

from rocm_kernel_verifier.pair import Output, Pair, verify_pair


@pytest.mark.parametrize("selection", [slice(None, None, 2), slice(1, None)], ids=["stride", "offset"])
def test_pair_abstains_when_copy_changes_input_geometry(selection):
    base, probe = ((torch.arange(1., 5.) + step)[selection] for step in (0, 1))
    output = Output("copy", base, probe - base, dtype=base.dtype)
    calls = []

    def contiguous_only(x):
        calls.append(x)
        return x if x.is_contiguous() and x.storage_offset() == 0 else torch.zeros_like(x)

    assert not torch.equal(contiguous_only(base), base)
    dense_pair = Pair((base.clone(),), (probe.clone(),), "step", (output,))
    assert verify_pair(dense_pair, contiguous_only)["status"] == "pass"
    calls.clear()

    report = verify_pair(Pair((base,), (probe,), "step", (output,)), contiguous_only)
    assert report["status"] == "abstain", report
    assert report["check"] == "base" and report["reason"] == "copy changed input stride or storage offset"
    assert not calls


@pytest.mark.parametrize("phase", ["base", "probe"])
def test_pair_abstains_when_copy_breaks_input_aliases(phase):
    x = torch.arange(1., 5.)
    view = x.view_as(x)
    assert view is not x and view.data_ptr() == x.data_ptr()
    assert view.stride() == x.stride() == (1,) and view.storage_offset() == x.storage_offset() == 0
    mask, changed = x.clone(), x + 1
    base, probe = (mask, changed) if phase == "base" else (changed, mask)
    output = Output("y", x + base + 1, probe - base, dtype=x.dtype)
    calls = []

    def candidate(x, mask):
        calls.append(x.data_ptr() == mask.data_ptr())
        return x.add_(1) + mask  # A shared mask observes the unintended increment.

    scratch = x.clone()
    assert not torch.equal(candidate(scratch, scratch.view_as(scratch)), x + mask + 1)
    assert calls == [True]
    calls.clear()

    dense_pair = Pair((x, base), (x, probe), "step", (output,))
    assert verify_pair(dense_pair, candidate) == {
        "device": "cpu", "status": "pass", "checks": ["base", "step", "probe"], "components": ["y"],
    }
    assert calls == [False, False]  # Reusing x across phases is legal.
    calls.clear()

    pair = Pair((x, view if phase == "base" else base), (x, view if phase == "probe" else probe),
                "step", (output,))
    report = verify_pair(pair, candidate)
    assert report == {"device": "cpu", "status": "abstain", "check": phase,
                      "reason": "copy would break input storage aliases", "reason_code": "unsupported_input"}, (report, calls)
    assert calls == ([False] if phase == "probe" else [])


def test_analytic_pair_abstains_for_unresolvable_edit_and_distinguishes_exception(monkeypatch):
    x = torch.tensor([1., 0.])
    p = x + 1
    pair = Pair((x,), (p,), "delta", (Output("y", x, p - x, 1., 1., x.dtype),))
    report = verify_pair(pair, lambda v: v)
    assert (report["status"], report["reason_code"]) == ("abstain", "unobservable_probe")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert verify_pair(pair, lambda v: v, device="cuda")["reason_code"] == "resource_unavailable"
    assert verify_pair(pair, lambda v: v, device="mps")["reason_code"] == "unsupported_input"
    pair.outputs[0].base_bound = -1
    assert verify_pair(pair, lambda v: v)["reason_code"] == "invalid_model"
    pair.outputs[0].base_bound = pair.outputs[0].probe_bound = 0
    assert verify_pair(pair, lambda v: v)["status"] == "pass"
    assert verify_pair(pair, lambda v: x)["reason_code"] == "mismatch"
    report = verify_pair(pair, lambda v: 1 / 0)
    assert (report["status"], report["reason_code"]) == ("error", "candidate_exception")
