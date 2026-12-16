"""Full-output checks for measured pairs with independent base/probe references."""

import math

import torch


def compare_screen_pair(base, probe, expected_base, expected_probe, *, atol=0.0, rtol=0.0):
    """Check base, probe and their delta under the original YAKK census budgets.

    Inputs are output tensors or mappings of named tensors. Recipes own decoding
    and ABI checks; the delta inherits both phases' absolute error budgets.
    """
    values = [base, probe, expected_base, expected_probe]
    single = isinstance(expected_base, torch.Tensor)
    for i in (2, 3, 0, 1):
        v = values[i]
        if single and isinstance(v, torch.Tensor):
            values[i] = {"out": v}
        elif single or not isinstance(v, dict) or not v or not all(isinstance(k, str) for k in v):
            return dict(status="abstain" if i >= 2 else "runtime_error",
                        reason_code="invalid_model" if i >= 2 else "mismatch", reason="invalid_expected_components" if i >= 2 else "candidate_output_abi", phase=("base", "probe")[i % 2])
        if i != 2 and values[i].keys() != values[2].keys():
            return dict(status="abstain" if i == 3 else "runtime_error",
                        reason_code="invalid_model" if i == 3 else "mismatch", reason="invalid_expected_components" if i == 3 else "candidate_output_abi", phase=("base", "probe")[i % 2])

    components, first, support = {}, None, 0
    for name in values[2]:
        tensors = [v[name] for v in values]
        for i in (2, 3, 0, 1):
            t = tensors[i]
            if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_complex() or t.shape != tensors[2].shape:
                return dict(status="abstain" if i >= 2 else "runtime_error",
                            reason_code="invalid_model" if i >= 2 else "mismatch", reason="invalid_expected_shape" if i >= 2 else "candidate_output_abi", component=name, phase=("base", "probe")[i % 2])
        n = tensors[0].numel()
        if not 0 < n <= 64 * 1024**2:
            return dict(status="abstain", reason_code="unsupported_input", reason="empty component or 64Mi-element budget exceeded", component=name)
        try:
            a, r = [float(v[name] if isinstance(v, dict) else v) for v in (atol, rtol)]
        except (KeyError, TypeError, ValueError, OverflowError):
            a = r = math.nan
        if not all(math.isfinite(x) and x >= 0 for x in (a, r)):
            return dict(status="abstain", reason_code="invalid_model", reason="missing or invalid tolerance", component=name)
        if any(t.is_quantized or t.is_meta or str(t.dtype).endswith("_x2") for t in tensors):
            return dict(status="abstain", reason_code="unsupported_input", reason="supply decoded values or explicit packed byte views", component=name)
        shape = list(tensors[0].shape)
        counts = dict(base=0, probe=0, delta=0)
        peak = dict.fromkeys(counts, 0.)
        changed = 0
        tensors = [t.detach().cpu().reshape(-1) for t in tensors]
        for start in range(0, n, 262144):
            chunk = [v[start:start + 262144].double() for v in tensors]
            if any(not t.is_floating_point() and (z.abs() >= 2**52).any() for t, z in zip(tensors, chunk)):
                return dict(status="abstain", reason_code="unsupported_input", reason="integer range exceeds exact delta budget", component=name)
            b, p, eb, ep = chunk
            for phase, actual, gold in (("base", b, eb), ("probe", p, ep), ("delta", p - b, ep - eb)):
                err = (actual - gold).abs()
                budget = (a + r * eb.abs()) + (a + r * ep.abs()) if phase == "delta" else a + r * gold.abs()
                if not (gold.isfinite() & budget.isfinite()).all():
                    return dict(status="abstain", reason_code="invalid_model", reason="nonfinite expected value or tolerance range", component=name)
                if (actual.isfinite() & ~err.isfinite()).any():
                    return dict(status="abstain", reason_code="unsupported_input", reason="finite error calculation overflow", component=name)
                if phase == "delta":
                    changed += int((gold.abs() > budget).sum())
                    if (b.isfinite() & p.isfinite() & ~actual.isfinite()).any():
                        return dict(status="abstain", reason_code="unsupported_input", reason="finite candidate delta overflow", component=name)
                bad = ~actual.isfinite() | (err > budget)
                count = int(bad.sum())
                counts[phase] += count
                peak[phase] = max(peak[phase], float(err.nan_to_num(nan=math.inf, posinf=math.inf).max()))
                if count and first is None:
                    j = int(bad.nonzero()[0, 0])
                    coord = torch.unravel_index(torch.tensor(start + j), shape) if shape else ()
                    first = dict(component=name, check=phase, coordinate=list(map(int, coord)))
                    for key, t in (("observed", actual), ("predicted", gold), ("abs_error", err), ("budget", budget)):
                        x = float(t[j])
                        first[key] = x if math.isfinite(x) else str(x)
        components[name] = dict(shape=shape, elements=n, atol=a, rtol=r, resolvable_changes=changed, errors=counts,
                                max_abs_error={k: v if math.isfinite(v) else str(v) for k, v in peak.items()})
        support += changed
    report = dict(status=("fail" if first else "pass") if support else "abstain", components=components, first=first,
                  resolvable_changes=support, reason="" if support else "expected change absent or inside delta tolerance")
    if report["status"] != "pass":
        report["reason_code"] = "mismatch" if support else "unobservable_probe"
    return report
