import torch


def check_handoff(producer: str, consumer: str, *, given: range, taken: range) -> dict:
    """Check one declared contiguous read against the interval handed over (same buffer/units).

    Extents must come from the actual producer/consumer. This does not observe ISA accesses
    or establish synchronization, lifetime, or correctness of the values in the interval.
    """
    if any(r.step != 1 or r.start < 0 or r.stop < r.start for r in (given, taken)):
        raise ValueError("expected nonnegative half-open intervals with unit stride")
    report = dict(producer=producer, consumer=consumer, given=[given.start, given.stop],
                  taken=[taken.start, taken.stop])
    if taken and (taken.start < given.start or taken.stop > given.stop):
        first = taken.start if taken.start < given.start else max(taken.start, given.stop)
        return report | {"status": "fail", "first_unowned": first}
    return report | {"status": "pass"}


def check_permutation(indices: torch.Tensor, rows: int) -> dict:
    """Check a one-to-one row handoff: every row in [0, rows) appears exactly once, in any order."""
    if type(rows) is not int or rows < 0 or indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a nonnegative row count and a 1-D int32/int64 row map")
    if indices.numel() != rows:
        return {"status": "fail", "expected_count": rows, "actual_count": indices.numel()}
    ordered = indices.sort().values
    mismatch = (ordered != torch.arange(rows, device=indices.device, dtype=torch.int64)).nonzero()
    if mismatch.numel():
        i = mismatch[0].item()
        return {"status": "fail", "sorted_position": i, "expected": i, "actual": ordered[i].item()}
    return {"status": "pass"}
