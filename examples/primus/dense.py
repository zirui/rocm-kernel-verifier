"""DENSE-CK-HYBRID-01: public blockwise gemm_fp8 VJPs with two controls."""

import torch

from rocm_kernel_verifier.measured import compare_measured_pair


def fixture(dtype, phase):
    a = torch.zeros(512, 256, dtype=dtype)
    b = torch.zeros(1024, 256, dtype=dtype)
    g = torch.zeros(512, 1024, dtype=dtype)
    a[5, 17], a[199, 141] = -1, .25
    b[9, 17], b[157, 141] = 1, .5
    g[5, 9], g[199, 157] = 1, (1 + phase) / 128
    # Only the two dyadic products contribute to each gradient.
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    da[5, 17], da[199, 141] = 1, (1 + phase) / 256
    db[9, 17], db[157, 141] = -1, (1 + phase) / 512
    return a, b, g, (da, db)


def run():
    from primus_turbo.pytorch.core import low_precision as lp
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager as manager
    from primus_turbo.pytorch.ops import gemm_fp8

    details = {}
    controls = clean = signature = True
    manager.set_auto_tune(False)
    for dtype in (torch.bfloat16, torch.float16):
        for backend, fmt in (("CK", "E5M2"), ("TRITON", "HYBRID"), ("CK", "HYBRID")):
            manager.set_gemm_backend(BackendType[backend])
            cfg = lp.Float8QuantConfig(format=lp.Format[fmt], granularity=lp.ScalingGranularity.BLOCKWISE, block_size=128)
            observed, expected = [], []
            for i in (0, 1):
                a, b, g, ref = fixture(dtype, i)
                a, b = a.cuda().requires_grad_(), b.cuda().requires_grad_()
                y = gemm_fp8(a, b, trans_a=False, trans_b=True, config=cfg, out_dtype=dtype)
                da, db = torch.autograd.grad(y, (a, b), g.cuda())
                if da.device != a.device or db.device != b.device:
                    raise ValueError("unexpected gradient device")
                observed.append((da.cpu(), db.cpu()))
                expected.append(ref)
            for j, (role, count) in enumerate((("dA", 1024), ("dB", 2048))):
                base, probe = (p[j] for p in observed)
                report = compare_measured_pair(base, probe, expected[0][j], expected[1][j])
                report["nan"] = [int(t.isnan().sum()) for t in (base, probe)]
                details[f"{dtype}/{backend}/{fmt}/{role}"] = report
                if backend == "CK" and fmt == "HYBRID":
                    clean &= report["status"] == "pass"
                    signature &= (report["nan"] == [count, count] and all(n == count for n in report["errors"].values())
                                  and bool(base[0, 17].isnan()) and torch.equal(base.isnan(), probe.isnan()))
                else:
                    controls &= report["status"] == "pass"
    return controls, clean, signature, details
