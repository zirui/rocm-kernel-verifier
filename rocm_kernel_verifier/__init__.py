"""Empirical reference, paired-response and replay checks for kernel outputs."""

import json
import math
from dataclasses import asdict, is_dataclass


def dumps_report(report, *, indent=None):
    """Serialize a verdict or result dataclass as strict JSON, without mutating it."""
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {clean(k): clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        return value

    data = asdict(report) if is_dataclass(report) else report
    return json.dumps(clean(data), allow_nan=False, indent=indent)
