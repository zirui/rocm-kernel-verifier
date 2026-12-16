from collections.abc import Callable

import torch


def verify_replay(control: Callable, probe: Callable, *, repeats: int) -> dict:
    """Compare two quiet controls, then up to repeats stressed calls, byte for byte.

    The caller owns fixed inputs, scheduling, and ordering of output writes and
    verifier reads (including the snapshot) before buffer reuse. All exposed bytes
    must be defined, not padding. This tests repeatability, not numeric correctness.
    `attempts` counts probe calls; `control_calls` counts quiet calls.
    """
    report = {"status": "abstain", "control_calls": 0, "attempts": 0}
    if type(repeats) is not int or repeats < 1:
        return report | {"reason": "repeats must be a positive integer", "reason_code": "invalid_model"}
    if not callable(control) or not callable(probe):
        return report | {"reason": "control and probe must be callable", "reason_code": "invalid_model"}

    baseline = []
    for phase, run, count, calls in (("control", control, 2, "control_calls"), ("probe", probe, repeats, "attempts")):
        for attempt in range(1, count + 1):
            report[calls] = attempt
            first = phase == "control" and attempt == 1
            issue = report | {"phase": phase, "status": "abstain" if phase == "control" else "fail",
                              "reason_code": "invalid_model" if phase == "control" else "mismatch"}
            try:
                values = run()
            except Exception as exc:
                return report | {"phase": phase, "reason_code": "candidate_exception",
                                 "reason": f"callback raised {type(exc).__name__}: {exc}"}
            values = values if isinstance(values, (tuple, list)) else (values,)
            if not first and len(values) != len(baseline):
                return issue | {"reason": "output count mismatch", "expected": len(baseline), "actual": len(values)}
            if not values:
                return issue | {"reason": "expected at least one output tensor"}
            for i, y in enumerate(values):
                detail = issue | {"component": i}
                if not isinstance(y, torch.Tensor):
                    return detail | {"reason": f"expected Tensor, got {type(y).__name__}"}
                if y.is_nested:
                    return detail | {"status": "abstain", "reason_code": "unsupported_input",
                                     "reason": "nested output has no dense byte view"}
                spec = (y.shape, y.dtype, y.device, y.layout)
                if not first and spec != baseline[i][0]:
                    return detail | {"reason": "output shape/dtype/device/layout mismatch",
                                     "expected": str(baseline[i][0]), "actual": str(spec)}
                if (y.layout != torch.strided or y.is_meta or y.is_quantized or
                        not y.is_contiguous() or y.is_conj() or y.is_neg()):
                    return detail | {"status": "abstain", "reason_code": "unsupported_input",
                                     "reason": "unsupported output representation for a byte view"}
                if not y.numel():
                    return detail | {"status": "abstain", "reason_code": "unsupported_input", "reason": "empty output tensor"}
                try:
                    data = y.detach().view(-1).view(torch.uint8)
                    if first:
                        baseline.append((spec, data.clone()))
                        continue
                    expected = baseline[i][1]
                    if torch.equal(data, expected):
                        continue
                except (RuntimeError, TypeError, NotImplementedError) as exc:
                    return detail | {"status": "abstain", "reason_code": "unsupported_input",
                                     "reason": f"byte snapshot/comparison unavailable: {exc}"}
                mismatch = detail | {"reason": "byte mismatch"}
                try:
                    index = (data != expected).max(dim=0).indices.item()
                    return mismatch | {"byte_index": index, "expected": expected[index].item(),
                                       "actual": data[index].item()}
                except (RuntimeError, TypeError, NotImplementedError) as exc:
                    return mismatch | {"location_unavailable": str(exc)}
    return report | {"status": "pass"}
