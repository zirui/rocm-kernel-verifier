"""Paired numerical evidence; expectations and bounds are candidate-independent."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch


@dataclass
class Output:
    name: str
    base: torch.Tensor
    delta: torch.Tensor
    base_bound: float | torch.Tensor = 0
    probe_bound: float | torch.Tensor = 0
    dtype: torch.dtype = torch.bfloat16

    def validate(self):
        """Check the model in FP64 before using it as an oracle."""
        for ref in (self.base, self.delta):
            if not (isinstance(ref, torch.Tensor) and ref.layout == torch.strided and
                    ref.device.type == "cpu" and ref.is_floating_point()):
                raise ValueError(f"{self.name}: expected real floating-point CPU model tensors")
        self.base, self.delta = self.base.double(), self.delta.double()
        if self.base.shape != self.delta.shape or not (self.base + self.delta).isfinite().all():
            raise ValueError(f"{self.name}: base and delta must be finite, with identical shapes and finite sum")
        bounds = []
        for bound in (self.base_bound, self.probe_bound):
            if isinstance(bound, torch.Tensor) and (bound.is_complex() or bound.layout != torch.strided):
                raise ValueError(f"{self.name}: expected real strided bounds")
            bound = torch.as_tensor(bound, device="cpu", dtype=torch.float64)
            if bound.shape not in ((), self.base.shape) or (bound < 0).any():
                raise ValueError(f"{self.name}: expected a nonnegative scalar or componentwise bound")
            bounds.append(bound)
        self.base_bound, self.probe_bound = bounds
        if not (self.base_bound + self.probe_bound).isfinite().all():
            raise ValueError(f"{self.name}: bounds must be finite with finite sum")


@dataclass
class Pair:
    base: tuple
    probe: tuple
    check: str
    outputs: tuple[Output, ...]


def copy_args(inputs, device="cpu"):
    return tuple(v.detach().to(device=device, copy=True) if isinstance(v, torch.Tensor) else v for v in inputs)


def signal_issue(outputs):
    """Don't certify an unobservable response, even if a reference would pass."""
    active = False
    for out in outputs:
        changed = out.delta != 0
        active |= bool(changed.any())
        if (changed & (out.delta.abs() <= out.base_bound + out.probe_bound)).any():
            return {"component": out.name, "reason": "combined bounds mask predicted delta"}
    return {} if active else {"reason": "no predicted response"}


def _mismatch(actual, expected, bound):
    bound = bound.expand_as(expected)
    nonfinite = ~actual.isfinite()
    if nonfinite.any():
        flat = nonfinite.flatten().int().argmax()
        reason = "nonfinite output"
    else:
        excess = (actual - expected).abs() - bound
        if not (excess > 0).any():
            return None
        flat = excess.argmax()
        reason = "outside error bound"
    index = tuple(int(i) for i in torch.unravel_index(flat, expected.shape)) if expected.ndim else ()
    value = actual[index].item()
    return {"reason": reason, "index": list(index), "actual": value if math.isfinite(value) else str(value),
            "expected": expected[index].item(), "error_bound": bound[index].item()}


def _supported(device):
    return device == "cpu" or (device == "cuda" and torch.cuda.is_available())


@torch.no_grad()
def verify_pair(pair: Pair, candidate: Callable, *, device: str = "cpu") -> dict:
    """Check the same prepared pair on any number of independent black boxes."""
    report = {"device": device}
    if not _supported(device):
        return report | {"status": "abstain", "reason": f"unsupported or unavailable device: {device}",
                         "reason_code": "resource_unavailable" if device == "cuda" else "unsupported_input"}
    # Recipe validation normalizes bounds and model tensors; leave the caller's pair alone.
    outputs = tuple(replace(out) for out in pair.outputs)
    for out in outputs:
        try:
            out.validate()
        except (TypeError, ValueError, RuntimeError) as exc:
            return report | {"status": "abstain", "check": "model", "component": out.name,
                             "reason": str(exc), "reason_code": "invalid_model"}
    issue = signal_issue(outputs)
    if issue:
        return report | {"status": "abstain", "check": pair.check, "reason_code": "unobservable_probe"} | issue

    snapshots = {}
    for phase, inputs in (("base", pair.base), ("probe", pair.probe)):
        unsupported = report | {"status": "abstain", "check": phase, "reason_code": "unsupported_input"}
        for v in inputs:
            if isinstance(v, torch.Tensor):
                if v.layout != torch.strided or v.is_nested or v.is_meta or v.is_quantized:
                    return unsupported | {"reason": "unsupported input tensor storage"}
            elif type(v) not in (int, float, bool, str, torch.dtype, type(None)):
                return unsupported | {"reason": "requires immutable non-tensor inputs"}
        args = copy_args(inputs, device)
        storage = set()
        for source, copied in zip(inputs, args):
            if not isinstance(source, torch.Tensor) or source.layout != torch.strided:
                continue
            if (source.stride(), source.storage_offset()) != (copied.stride(), copied.storage_offset()):
                return unsupported | {"reason": "copy changed input stride or storage offset"}
            # Independent copies cannot retain shared backing storage.
            if not source.numel() or source.device.type == "meta":
                continue
            ptr = source.untyped_storage().data_ptr()
            if ptr:
                key = (source.device, ptr)
                if key in storage:
                    return unsupported | {"reason": "copy would break input storage aliases"}
                storage.add(key)
        target = next((v.device for v in args if isinstance(v, torch.Tensor)), None)
        if target is None:
            return unsupported | {"reason": "pair requires at least one tensor input"}
        failure = report | {"status": "fail", "check": phase, "reason_code": "mismatch"}
        try:
            result = candidate(*args)
        except Exception as exc:
            return failure | {"status": "error", "reason_code": "candidate_exception",
                              "reason": f"candidate raised {type(exc).__name__}: {exc}"}
        if len(outputs) == 1:
            results = (result,)  # single-output tasks return a Tensor, not a tuple
        elif isinstance(result, (tuple, list)) and len(result) == len(outputs):
            results = result
        else:
            return failure | {"reason": f"expected {len(pair.outputs)} output tensors"}

        for i, (y, out) in enumerate(zip(results, outputs)):
            detail = failure | {"component": out.name, "output_index": i}
            if not isinstance(y, torch.Tensor):
                return detail | {"reason": f"expected Tensor, got {type(y).__name__}"}
            spec = (y.shape, y.dtype, y.device, y.layout)
            wanted = (out.base.shape, out.dtype, target, torch.strided)
            if spec != wanted:
                return detail | {"reason": "bad output shape/dtype/device/layout",
                                 "actual": str(spec), "expected": str(wanted)}
            actual = y.detach().to(device="cpu", dtype=torch.float64, copy=True)
            if y.is_complex() or (not y.is_floating_point() and (actual.abs() >= 2**52).any()):
                return detail | {"status": "abstain", "reason_code": "unsupported_input",
                                 "reason": "requires real outputs within exact FP64 delta range"}
            if phase == "base":
                snapshots[i] = actual
                checks = [("base", actual, out.base, out.base_bound)]
            else:
                checks = [(pair.check, actual - snapshots[i], out.delta, out.base_bound + out.probe_bound),
                          ("probe", actual, out.base + out.delta, out.probe_bound)]
            for check, observed, expected, bound in checks:
                mismatch = _mismatch(observed, expected, bound)
                if mismatch:
                    return detail | {"check": check} | mismatch
    return report | {"status": "pass", "checks": ["base", pair.check, "probe"],
                     "components": [out.name for out in pair.outputs]}
