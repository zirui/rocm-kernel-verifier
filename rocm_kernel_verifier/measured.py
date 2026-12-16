"""Exact paired check for already observed dyadic fixtures and decoded payloads."""

import torch


def compare_measured_pair(base, probe, expected_base, expected_probe):
    """Count every violating coordinate, including changes outside predicted support.

    Four identically typed/shaped real tensors; compare CPU blocks in FP64. This
    exact oracle is for small exact values, not arbitrary FP64/integer differences.
    """
    tensors = (expected_base, expected_probe, base, probe)
    if not isinstance(base, torch.Tensor) or not all(isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_meta and
               t.shape == base.shape and t.dtype == base.dtype for t in tensors):
        raise ValueError("paired output shape/dtype/layout mismatch")
    if base.dtype not in (torch.uint8, torch.int16, torch.int32, torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("supply decoded FP32 or supported exact payloads")
    values = [t.detach().reshape(-1).cpu() for t in tensors]
    errors = dict(base=0, probe=0, delta=0)
    support = forbidden = 0
    first = {}
    for start in range(0, base.numel(), 262144):
        eb, ep, b, p = (v[start:start + 262144].double() for v in values)
        if not (eb.isfinite() & ep.isfinite()).all():
            raise ValueError("nonfinite oracle")
        d, ed = p - b, ep - eb
        support += int((ed != 0).sum())
        forbidden += int(((ed == 0) & (d != 0)).sum())
        for name, actual, gold in (("base", b, eb), ("probe", p, ep), ("delta", d, ed)):
            bad = actual != gold
            count = int(bad.sum())
            errors[name] += count
            if count and name not in first:
                i = int(bad.int().argmax())
                index = torch.unravel_index(torch.tensor(start + i), base.shape) if base.ndim else ()
                x = actual[i].item()
                first[name] = {"index": list(map(int, index)), "actual": x if actual[i].isfinite() else str(x),
                               "expected": gold[i].item()}
    status = ("fail" if first else "pass") if support else "abstain"
    report = dict(status=status, errors=errors, predicted_changes=support, forbidden_changes=forbidden, first=first)
    if status != "pass":
        report["reason_code"] = "mismatch" if support else "unobservable_probe"
    return report
