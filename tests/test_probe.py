import json

import pytest
import torch

from rocm_kernel_verifier.probe import generate_probe
from rocm_kernel_verifier.pair import verify_pair


def test_swiglu_seeded_swap_is_externally_replayable():
    # Primus swiglu_with_probs(x, probs, row_mask=None, clamp_limit=None).
    def glu(x, p, mask, clamp):
        gate, up = x.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up * p[:, None]

    def honest(x, p, mask, clamp):
        gate, up = x.chunk(2, -1)
        return gate * gate.sigmoid() * up * p[:, None]

    x = torch.arange(2048).reshape(8, 256).float() / 2048 + 0.25
    args = (x, torch.ones(8), None, None)
    edits = []
    for seed in range(4):
        opts = dict(vary=(0,), bounds={"y": 2e-6}, seed=seed)
        pair, meta = generate_probe(glu, args, **opts)
        assert meta == generate_probe(glu, args, **opts)[1]
        edit = json.loads(json.dumps(meta, allow_nan=False))["edit"]
        i, j = edit["flat_indices"]
        edits.append((i, j))
        assert edit["arg"] == 0 and x.flatten()[[i, j]].tolist() == edit["old"]
        replay = x.clone()
        replay.view(-1)[[i, j]] = x.new_tensor(edit["new"])
        assert torch.equal(replay, pair.probe[0])
        model, = pair.outputs
        assert torch.equal(model.base + model.delta, glu(replay, *args[1:]))
        assert verify_pair(pair, honest)["status"] == "pass"
        ignored = verify_pair(pair, lambda *unused: glu(*args))
        assert (ignored["status"], ignored["check"]) == ("fail", "swap_delta")
    assert len(set(edits)) == 4
    assert [i for i, j in edits[:3]] == [0, x.numel() - 1, x.shape[-1]]
    assert 0 < edits[3][0] < x.numel() - 1


def test_tensorwise_fp8_exact_bytes_and_unchanged_scale():
    # quantize_fp8(x, E4M3FN, TENSORWISE), exposing its payload as one byte per lane.
    def quant(x, dt):
        scale = x.float().abs().max() / torch.finfo(dt).max
        return (x.float() / scale).to(dt).view(torch.uint8), scale

    x = torch.tensor([224, 1, -1, 2, -2, 1, -1, 2], dtype=torch.bfloat16).repeat(32, 16)
    args = (x, torch.float8_e4m3fn)
    pair, _ = generate_probe(quant, args, vary=(0,), bounds={"codes": 0, "scale_inv": 0})
    codes, scale = pair.outputs
    assert torch.count_nonzero(codes.delta) == 2
    assert scale.base.item() == 0.5 and scale.delta.item() == 0

    def table(x, dt):
        # amax 224 -> scale_inv 1/2: magnitudes 448, 2, 4 encoded as 7e, 40, 48.
        mag = torch.where(x.abs() == 224, 0x7e, torch.where(x.abs() == 1, 0x40, 0x48))
        return (mag | ((x < 0).int() << 7)).byte(), torch.tensor(0.5)

    assert verify_pair(pair, table)["status"] == "pass"
    wrong = verify_pair(pair, lambda *a: (table(*a)[0], torch.tensor(1.)))
    assert (wrong["status"], wrong["check"], wrong["component"]) == ("fail", "base", "scale_inv")


@pytest.mark.parametrize("reduction", [torch.sum, torch.linalg.vector_norm])
def test_replacement_reaches_permutation_invariant_outputs(reduction):
    x = torch.ones(8, dtype=torch.bfloat16)
    ref = lambda x, axis: reduction(x.double()) + axis
    args, opts = (x, 2), dict(vary=(0,), bounds={"y": 0})
    assert generate_probe(ref, args, **opts)[0] is None
    pair, meta = generate_probe(ref, args, replacement=2.003, **opts)
    assert meta["edit"] == {"arg": 0, "flat_indices": [0], "old": [1.0], "new": [2.0]}
    assert pair.probe[1] == 2 and verify_pair(pair, ref)["status"] == "pass"
    assert verify_pair(pair, lambda *a: ref(*args))["check"] == "replacement_delta"


def test_tensorwise_replacement_changes_both_payload_and_scale():
    x = torch.full((32, 128), 224, dtype=torch.bfloat16)
    def ref(x):
        scale = x.float().abs().max() / 448
        return (x.float() / scale).to(torch.float8_e4m3fn).view(torch.uint8), scale

    opts = dict(vary=(0,), bounds={"codes": 0, "scale": 0})
    assert generate_probe(ref, (x,), **opts)[0] is None
    pair, _ = generate_probe(ref, (x,), replacement=448, **opts)
    codes, scale = pair.outputs
    assert scale.base == scale.delta == .5 and codes.delta.count_nonzero() == x.numel()-1
    assert verify_pair(pair, ref)["status"] == "pass"
    stale = verify_pair(pair, lambda x: (ref(x)[0], torch.tensor(.5)))
    assert stale["status"] == "fail" and stale["component"] == "scale"


@pytest.mark.parametrize("value,budget,reason", [(1.001, 0, "equal"), (float('nan'), 0, "finite"),
    (1e40, 0, "nonfinite"), (2, 0, "domain"), (1.5, .3, "bounds")])
def test_replacement_fails_closed(value, budget, reason):
    x = torch.ones(4, dtype=torch.bfloat16)
    pair, meta = generate_probe(torch.sum, (x,), vary=(0,), bounds={"y": budget},
                                valid=lambda a: a.max() < 2, replacement=value, max_attempts=3)
    assert pair is None and reason in meta["reason"] and meta["attempts"] <= 3


def test_sort_chunks_by_map_detects_leak_to_an_unchanged_row():
    # Primus forward map stores destination per source token. Copy probabilities too.
    def reorder(x, dest, probs, n, h, forward):
        src = dest.argsort()
        return x[src], probs[src]

    n, h = 64, 128
    x = (torch.arange(n * h).view(n, h) % 31).bfloat16()
    dest = (torch.arange(n, dtype=torch.int32) + 16) % n
    args = (x, dest, torch.arange(n).float() / n, n, h, True)
    pair, _ = generate_probe(reorder, args, vary=(0,), bounds={"tokens": 0, "probs": 0})
    assert torch.equal(dest, pair.probe[1])
    def scatter(x, dest, probs, n, h, forward):
        y, p = torch.empty_like(x), torch.empty_like(probs)
        y[dest.long()], p[dest.long()] = x, probs
        return y, p

    assert verify_pair(pair, scatter)["status"] == "pass"
    clean_row = int((pair.outputs[0].delta == 0).all(-1).nonzero()[0].item())

    def leak(*a):
        y, p = reorder(*a)
        y[clean_row, 0] += (a[0] != x).any()
        return y, p

    r = verify_pair(pair, leak)
    assert (r["status"], r["check"], r["index"], r["expected"]) == ("fail", "swap_delta", [clean_row, 0], 0)


def test_destructive_reference_and_candidates_cannot_modify_pair_or_sample():
    x = torch.arange(8., requires_grad=True)
    original, buf = x.detach().clone(), torch.empty_like(x)

    def reference(x):
        return buf.copy_(x.add_(2))

    pair, meta = generate_probe(reference, (x,), vary=(0,), bounds={"y": .25})
    assert torch.equal(x, original)
    x.detach().zero_()
    buf.fill_(float("nan"))
    for _ in range(2):
        signs = iter((.25, -.25))  # both within budget, delta needs their sum

        def inplace(x):
            assert not torch.is_grad_enabled() and not x.requires_grad
            return x.add_(2 + next(signs))

        assert verify_pair(pair, inplace)["status"] == "pass"
    assert torch.equal(pair.base[0], original) and pair.outputs[0].base_bound == .25
    assert meta["sample_sha256"] != generate_probe(reference, (x,), vary=(0,), bounds={"y": .25})[1]["sample_sha256"]


def test_search_ignores_unobservable_payload_and_vetoed_swaps():
    x, y = torch.arange(8.), torch.arange(8.) + 2
    opts = dict(vary=(0, 1), bounds={"y": 0}, max_attempts=2)
    pair, meta = generate_probe(lambda x, y: y, (x, y), **opts)
    assert pair is not None and (meta["attempts"], meta["edit"]["arg"]) == (2, 1)
    pair, meta = generate_probe(lambda x, y: y, (x, y), valid=lambda a, b: torch.equal(b, y), **opts)
    assert pair is None and meta["attempts"] == 2 and "domain" in meta["reason"]


@pytest.mark.parametrize("ref,x,budget,reason", [
    (lambda x: x, torch.ones(3), 0, "equal"),
    (lambda x: x.sum(), torch.arange(2.), 0, "no predicted response"),
    (lambda x: x, torch.arange(2.), .5, "combined bounds"),
    (lambda x: x * float("nan"), torch.arange(2.), 0, "nonfinite"),
    (lambda x: x, torch.arange(2), 0, "floating payload"),
    (lambda x: x, torch.arange(6.)[::2], 0, "contiguous"),
])
def test_abstains_without_pair(ref, x, budget, reason):
    pair, meta = generate_probe(ref, (x,), vary=(0,), bounds={"y": budget}, max_attempts=3)
    assert pair is None and meta["status"] == "abstain" and reason in meta["reason"]
    assert 0 <= meta["attempts"] <= 3


def test_unstable_or_aliased_inputs_cannot_be_certified():
    x = torch.arange(4.)
    # Stable on base; looks like a response on probe but disagrees on repetition.
    bias = iter((1., 2.))
    ref = lambda a: a if torch.equal(a, x) else a + next(bias)
    p, m = generate_probe(ref, (x,), vary=(0,), bounds={"y": 0})
    assert p is None and "unstable" in m["reason"] and m["attempts"] == 1
    assert m["reason_code"] == "invalid_model"
    p, m = generate_probe(torch.add, (x, x), vary=(0,), bounds={"y": 0})
    assert p is None and "aliases" in m["reason"] and m["attempts"] == 0
    assert m["reason_code"] == "unsupported_input"
