"""Candidate-blind search over edits in declared floating-point payloads."""

import hashlib
import io
import math
import random

import torch

from .pair import Output, Pair, copy_args, signal_issue


def _observe(reference, inputs, count):
    """Snapshot twice on fresh arguments; a drifting oracle is not a signal."""
    previous = None
    for _ in range(2):
        result = reference(*copy_args(inputs))
        values = (result,) if count == 1 else result
        if not isinstance(values, (tuple, list)) or len(values) != count:
            raise ValueError(f"expected {count} reference outputs")
        current = []
        for y in values:
            if not (isinstance(y, torch.Tensor) and y.device.type == "cpu" and y.layout == torch.strided
                    and not y.is_complex() and not y.is_quantized):
                raise ValueError("reference must return real dense CPU tensors")
            model = y.detach().to(dtype=torch.float64, copy=True)
            if not model.isfinite().all():
                raise ValueError("nonfinite reference output")
            if not y.is_floating_point() and (model.abs() >= 2**53).any():
                raise ValueError("integer output outside exact FP64 comparison range")
            current.append((y.dtype, model))
        if previous is not None and any(dt != dt0 or not torch.equal(t, t0)
                                        for (dt, t), (dt0, t0) in zip(current, previous)):
            raise ValueError("unstable reference on identical inputs")
        previous = current
    return current


@torch.no_grad()
def generate_probe(reference, inputs, *, vary, bounds, seed=0, max_attempts=16, valid=None, replacement=None):
    """Return (Pair, replay metadata), or (None, abstention). No candidate is consulted.

    Inputs must be a valid sample. `vary` declares positional payloads where a
    swap is legal, or pass one finite `replacement` to set a single lane instead.
    `valid(*args)` can further restrict the rounded edited sample. `bounds` maps ordered
    output names to absolute per-phase budgets for this reference and domain.
    """
    meta = {"attempts": 0}
    code = "invalid_model"
    try:
        if (type(seed) is not int or not 0 <= seed < 2**63 or
                type(max_attempts) is not int or not 1 <= max_attempts <= 64):
            raise ValueError("requires a nonnegative int64 seed and 1..64 attempts")
        if not bounds or not all(isinstance(k, str) and type(b) in (int, float) and b >= 0 and math.isfinite(2 * b)
                                 for k, b in bounds.items()):
            raise ValueError("bounds must name each output with a finite nonnegative per-phase budget")
        if (not isinstance(vary, (tuple, list)) or not vary or
                not all(type(i) is int and 0 <= i < len(inputs) for i in vary)):
            raise ValueError("vary must list positional payload indices")
        if replacement is not None and (type(replacement) not in (int, float) or not math.isfinite(replacement)):
            raise ValueError("replacement must be a finite real scalar")
        meta.update(seed=seed, max_attempts=max_attempts, vary=list(vary), bounds=dict(bounds))
        code = "unsupported_input"
        storage = set()
        for v in inputs:
            if isinstance(v, torch.Tensor):
                if (v.device.type != "cpu" or v.layout != torch.strided or
                        not v.is_contiguous() or v.storage_offset() != 0):
                    raise ValueError("requires contiguous CPU tensor inputs with zero storage offset")
                ptr = v.untyped_storage().data_ptr()
                if v.numel() and ptr in storage:
                    raise ValueError("input storage aliases are unsupported")
                storage.add(ptr)
            elif type(v) not in (int, float, bool, str, torch.dtype, type(None)):
                raise ValueError("non-tensor arguments must be immutable scalars, dtypes or None")
        for i in vary:
            x = inputs[i]
            if not (isinstance(x, torch.Tensor) and x.is_floating_point() and
                    x.numel() >= 2 and x.double().isfinite().all()):
                raise ValueError("vary requires finite floating payloads with at least two elements")

        base = copy_args(inputs)
        with io.BytesIO() as buf:
            torch.save(base, buf)
            meta["sample_sha256"] = hashlib.sha256(buf.getbuffer()).hexdigest()
        code = "invalid_model"
        if valid is not None and not valid(*copy_args(base)):
            raise ValueError("base outside declared domain")
        before = _observe(reference, base, len(bounds))
        rng = random.Random(seed)
        for attempt in range(max_attempts):
            code = "invalid_model"
            meta["attempts"] = attempt + 1
            arg = vary[attempt % len(vary)]
            x = base[arg]
            n = x.numel()
            # Rotate one anchor through the ends, a row boundary and an interior lane.
            boundary = x.shape[-1] if x.shape[-1] < n else n // 2
            interior = rng.randrange(1, n - 1) if n > 2 else 0
            anchors = (0, n - 1, boundary, interior)
            i = anchors[(seed + attempt // len(vary)) % len(anchors)]
            if replacement is None:
                j = rng.randrange(n - 1)
                indices = [i, j + (j >= i)]  # skip i
                old = [x.view(-1)[k].item() for k in indices]
                new, check = old[::-1], "swap_delta"
            else:
                indices, old = [i], [x.view(-1)[i].item()]
                new, check = [x.new_tensor(replacement).item()], "replacement_delta"
                if not math.isfinite(new[0]):
                    raise ValueError("replacement is nonfinite in payload dtype")
            if old == new:
                code, reason = "unobservable_probe", "sampled values are equal"
                continue
            probe = list(copy_args(base))
            for k, value in zip(indices, new):
                probe[arg].view(-1)[k] = value
            if valid is not None and not valid(*copy_args(probe)):
                code, reason = "unsupported_input", "edit outside declared domain"
                continue
            after = _observe(reference, probe, len(bounds))
            outputs = []
            for (name, bound), (dt, y), (dt1, z) in zip(bounds.items(), before, after):
                if dt != dt1 or y.shape != z.shape:
                    raise ValueError("reference shape or dtype changed across edit")
                delta = z - y
                if not torch.equal(y + delta, z):
                    raise ValueError("FP64 base + delta cannot reproduce probe")
                outputs.append(Output(name, y, delta, bound, bound, dt))
            issue = signal_issue(outputs)
            if issue:
                code, reason = "unobservable_probe", issue["reason"]
                continue
            edit = {"arg": arg, "flat_indices": indices, "old": old, "new": new}
            return Pair(base, tuple(probe), check, tuple(outputs)), meta | {"status": "generated", "edit": edit}
    except Exception as exc:  # Bad sample, domain or trusted reference, not a candidate failure.
        reason = f"{type(exc).__name__}: {exc}"
    return None, meta | {"status": "abstain", "reason": reason, "reason_code": code}
