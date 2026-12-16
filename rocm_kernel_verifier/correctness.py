from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch


PASSED = "passed"
INCORRECT_OUTPUT_COUNT = "incorrect_output_count"
INCORRECT_SHAPE = "incorrect_shape"
INCORRECT_DTYPE = "incorrect_dtype"
INCORRECT_DEVICE = "incorrect_device"
INCORRECT_NUMERICAL = "incorrect_numerical"


@dataclass(frozen=True)
class CorrectnessResult:
    status: str
    max_abs_error: float
    max_rel_error: float
    matched_ratio: float
    atol: float
    rtol: float
    message: str = ""
    min_snr_db: float | None = None
    required_snr_db: float | None = None
    metric: str = "allclose"
    reason_code: str | None = None
    witness: dict[str, Any] | None = field(default=None, hash=False)

    @property
    def passed(self) -> bool:
        return self.status == PASSED


def normalize_outputs(outputs: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(outputs, torch.Tensor):
        return (outputs,)
    if isinstance(outputs, (tuple, list)) and all(isinstance(x, torch.Tensor) for x in outputs):
        return tuple(outputs)
    raise TypeError("Task functions must return a tensor or a tuple/list of tensors")


def compare_outputs(
    actual: Any,
    expected: Any,
    *,
    atol: float,
    rtol: float,
    required_matched_ratio: float = 1.0,
    allow_dtype_mismatch: bool = False,
    correctness_metric: str = "allclose",
    min_snr_db: float | None = None,
    expected_device: str | torch.device | None = None,
) -> CorrectnessResult:
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)) or not 0 <= required_matched_ratio <= 1:
        raise ValueError("invalid comparison tolerance or matched ratio")
    if correctness_metric not in ("allclose", "snr") or (correctness_metric == "snr" and
            (min_snr_db is None or not math.isfinite(min_snr_db))):
        raise ValueError("expected allclose or snr with a finite threshold")
    device = torch.device(expected_device) if expected_device is not None else None
    actual_tensors = normalize_outputs(actual)
    expected_tensors = normalize_outputs(expected)

    if not expected_tensors or any(not t.numel() or not t.isfinite().all() or t.is_complex() for t in expected_tensors):
        raise ValueError("oracle requires nonempty finite real reference tensors")

    def rejected(status, message, witness=None):
        return CorrectnessResult(status, math.inf, math.inf, 0., atol, rtol, message,
                                 required_snr_db=min_snr_db, metric=correctness_metric,
                                 reason_code="mismatch", witness=witness)

    if len(actual_tensors) != len(expected_tensors):
        return rejected(INCORRECT_OUTPUT_COUNT, f"expected {len(expected_tensors)} outputs, got {len(actual_tensors)}")
    max_abs = max_rel = 0.
    matched_count = total_elems = 0
    min_observed_snr = math.inf
    witness = None
    for idx, (y, ref) in enumerate(zip(actual_tensors, expected_tensors)):
        if device is not None and (y.device.type != device.type or (device.index is not None and y.device != device)):
            return rejected(INCORRECT_DEVICE, f"output {idx}: expected device {device}, got {y.device}")
        if y.shape != ref.shape:
            return rejected(INCORRECT_SHAPE, f"output {idx}: expected shape {ref.shape}, got {y.shape}")
        if y.dtype != ref.dtype and not allow_dtype_mismatch:
            return rejected(INCORRECT_DTYPE, f"output {idx}: expected dtype {ref.dtype}, got {y.dtype}")
        if y.is_complex():
            raise ValueError("complex output not supported")
        finite = y.isfinite()
        if not finite.all():
            flat = int(finite.logical_not().flatten().int().argmax())
            coord = tuple(map(int, torch.unravel_index(torch.tensor(flat), y.shape))) if y.ndim else ()
            expected = ref[coord].item()
            return rejected(INCORRECT_NUMERICAL, f"output {idx}: contains NaN or Inf",
                            dict(output_index=idx, coordinate=list(coord), actual=y[coord].item(),
                                 expected=expected, budget=atol + rtol * abs(expected)))
        yf, rf = y.detach().to(device=ref.device, dtype=torch.float64), ref.detach().double()
        if any(not t.is_floating_point() and (v.abs() >= 2**52).any() for t, v in ((y, yf), (ref, rf))):
            raise ValueError("integer outside exact FP64 delta range; use a dedicated oracle")
        error = (yf - rf).abs()
        budget = atol + rtol * rf.abs()
        signal, noise = rf.norm().square().item(), error.norm().square().item()
        if not (math.isfinite(signal) and math.isfinite(noise) and budget.isfinite().all()):
            raise ValueError("FP64 comparison overflow")
        max_abs = max(max_abs, error.max().item())
        max_rel = max(max_rel, (error / rf.abs().clamp_min(1e-12)).max().item())
        matched = int((error <= budget).sum())
        matched_count += matched
        total_elems += y.numel()
        # kernel-evals power convention, including its epsilon and zero-reference case.
        if signal:
            snr = 10 * (math.log10(signal) - math.log10(noise + 1e-12))
        elif (scale := rf.abs().max()).item() != 0:
            # Recover log power without squaring a tiny nonzero reference.
            log_norm = math.log10(scale.item()) + math.log10((rf / scale).norm().item())
            snr = 20 * log_norm - 10 * math.log10(noise + 1e-12)
        else:
            # With an exactly zero reference any nonzero error fails, even if its square underflows.
            snr = -math.inf if error.count_nonzero() else math.inf
        if correctness_metric == "snr":
            record = snr < min_observed_snr and snr < min_snr_db
        else:
            record = witness is None and matched < y.numel()
        if record:
            excess = error if correctness_metric == "snr" else error - budget
            flat = int(excess.argmax())
            coord = tuple(map(int, torch.unravel_index(torch.tensor(flat), y.shape))) if y.ndim else ()
            witness = dict(output_index=idx, coordinate=list(coord), actual=yf[coord].item(),
                           expected=rf[coord].item(), budget=budget[coord].item())
        min_observed_snr = min(min_observed_snr, snr)

    matched = matched_count / total_elems
    if correctness_metric == "snr":
        status = PASSED if min_observed_snr >= min_snr_db else INCORRECT_NUMERICAL
        message = "" if status == PASSED else f"min_snr_db {min_observed_snr:.2f} below required {min_snr_db:.2f}"
    else:
        status = PASSED if matched >= required_matched_ratio else INCORRECT_NUMERICAL
        message = ""
    return CorrectnessResult(
        status=status,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        matched_ratio=matched,
        atol=atol,
        rtol=rtol,
        message=message,
        min_snr_db=min_observed_snr,
        required_snr_db=min_snr_db,
        metric=correctness_metric,
        reason_code=None if status == PASSED else "mismatch",
        witness=None if status == PASSED else witness,
    )


def verify_reference(candidate, reference, make_inputs, *, expected_device=None, **options) -> CorrectnessResult:
    """Recreate identical inputs for each call; optionally require a candidate output device."""
    expected = tuple(t.detach().clone() for t in normalize_outputs(reference(*make_inputs())))
    actual = candidate(*make_inputs())
    return compare_outputs(actual, expected, expected_device=expected_device, **options)
