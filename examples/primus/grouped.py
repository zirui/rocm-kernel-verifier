"""GROUPED-01: empty expert, one BF16 weight edit, forced public backends."""

import torch

from rocm_kernel_verifier.correctness import compare_outputs
from rocm_kernel_verifier.measured import compare_measured_pair

LENGTHS = [127, 0, 1, 129, 255, 257, 63, 65, 31, 33, 64, 128, 256, 111, 221, 307]
Q = 1 / 256


def operands(lengths, n, k, device):
    a = torch.zeros(sum(lengths), k, dtype=torch.bfloat16, device=device)
    w = a.new_zeros(len(lengths), n, k)
    a[::2, 0], a[1::2, 0] = 1, -1
    w[:, ::64, 0] = 1
    start = 0
    for g, size in enumerate(lengths):
        w[g, 1 + g, 0] = Q
        if size:
            a[start + size // 2, -1] = -1
            a[start, -1] = a[start + size - 1, -1] = 1
        start += size
    return a, w


def prediction(lengths, n, compact=False):
    # Compact slots are a diagnostic model only, never a candidate implementation.
    base = torch.zeros(sum(lengths), n, dtype=torch.bfloat16)
    base[::2, ::64], base[1::2, ::64] = 1, -1
    delta = torch.zeros_like(base)
    start = active = 0
    for g, size in enumerate(lengths):
        if not size:
            continue
        slot = active if compact else g
        base[start:start + size, 1 + slot] = Q
        base[start + (1 - start % 2):start + size:2, 1 + slot] = -Q
        if slot == 3:
            delta[start + size // 2, -1] = -Q
            delta[start, -1] = delta[start + size - 1, -1] = Q
        start += size
        active += 1
    return base, base + delta


def run():
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager as manager
    from primus_turbo.pytorch.ops import grouped_gemm

    lens = torch.tensor(LENGTHS, device="cuda")
    expected = prediction(LENGTHS, 7168)
    compact = prediction(LENGTHS, 7168, compact=True)
    details = {}
    manager.set_auto_tune(False)
    for name in ("TRITON", "HIPBLASLT"):
        manager.set_grouped_gemm_backend(BackendType[name])
        a, w = operands(LENGTHS, 7168, 2048, "cuda")
        a.requires_grad_()
        results = []
        for phase in ("base", "probe"):
            if phase == "probe":
                w = w.detach().clone()
                w[3, -1, -1] = Q
            y = grouped_gemm(a, w.requires_grad_(), lens, trans_b=True, num_cu=256, schedule="static")
            if y.device != a.device:
                raise ValueError("unexpected grouped output device")
            results.append(y.detach().cpu())
        report = compare_measured_pair(*results, *expected)
        closeness = [compare_outputs(y, ref, atol=.01, rtol=.01) for y, ref in zip(results, expected)]
        report["allclose"] = [r.passed for r in closeness]
        report["snr_db"] = [r.min_snr_db for r in closeness]
        details[name] = report
    controls = details["TRITON"]["status"] == "pass"
    signature = compare_measured_pair(*results, *compact)["status"] == "pass"
    approx = all(report["allclose"]) and all(v is not None and v > 45 for v in report["snr_db"])
    return controls, report["status"] == "pass", signature and approx, details
