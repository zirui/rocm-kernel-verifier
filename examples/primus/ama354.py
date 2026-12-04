#!/usr/bin/env python3
"""Bitwise replay of the original dense MXFP4 dGLU on one MI355X (opt-in)."""

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path

COMMIT = "25fb2df6b2ee8bd14e9a93522c54dbc60b1903ef"
SOURCES = {
    "pytorch.core.low_precision": "92bddebf42b39db38fa878137c55624daa8164584ef72b63433caf8ed5d56b05",
    "pytorch.ops.mlp_fp4": "fa31156344d798537f677c0d68e28d240f734a2721b8cfd201af10ee1e0f4c4f",
    "pytorch.ops.quantization": "7efbf5565a6b0cc38211f8844c2ebedbe73b94e55f2989e9d3ba848e4df9434d",
    "pytorch.kernels.quantization.quantization_impl": "9ca0a412f3a01c65e02d2c31d22f1d9e2bf767ad8599c31fd6d994ec1d9a3326",
    "pytorch.kernels.gemm.gemm_fp4_impl_stock": "b610f81d021370725db23e3afbf90b940d68a7828d585d1cc3c4d042f236c7a9",
    "flydsl.gemm.gemm_mxfp4_kernel_stock": "516b2b122ced2df8cbcb5026f20a95bec087205217a246e6554bf505559f1c6c",
    "flydsl.quantization.mxfp4_quant_kernel_stock": "287392f36aa1b3aff5bcb89946ce9625cc0d47150478b0ee69ebeb113d3b076a",
    "flydsl.utils.gemm_epilogue_helper": "d91bb952439c4f0b22cbd70a03d410d8cd91636c4c485a15ae6ae8cb6db40c92",
}
T, H, F, SEED = 32768, 4096, 14336, 0
NAMES = ("gl_row", "gl_row_scale", "gl_col", "gl_col_scale")


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(selected, repeats, check):
    """Only the full sequence can establish a controlled overlap witness."""
    phases = ("quiet", "serialized", "overlap") if selected == "all" else (selected,)
    for phase in phases:
        report, timing = check(phase)
        attempts = report["attempts"]
        stable = report["control_calls"] == 2 and report.get("phase") != "control"
        mismatch = (report["status"], report.get("phase"), report.get("reason")) == ("fail", "probe", "byte mismatch")
        schedule_ok = (phase == "quiet" or
                       (timing["measured"] == attempts and timing["positive"] == (attempts if phase == "overlap" else 0)))
        outcome, code = "inconclusive", 2
        if stable and schedule_ok and report["status"] == "pass" and attempts == repeats:
            outcome, code = "right_censored_no_mismatch", 0
        elif (stable and mismatch and phase == "overlap" and "byte_index" in report and timing["measured"] == attempts and
              timing.get("last_ms", {}).get("intersection", 0) > 0):
            outcome, code = ("controlled_overlap_mismatch", 1) if selected == "all" else ("standalone_overlap_mismatch", 2)
        emit("result", selection=selected, phase=phase, requested=repeats, outcome=outcome, yakk=report, timing=timing,
             first_component=NAMES[report["component"]] if report.get("reason") == "byte mismatch" else None)
        if code:
            return code  # Do not test overlap past a failed or incomplete control condition.
    return 0


def worker(phase, repeats):
    flags = {key: os.getenv(key) for key in ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE", "FLUX_FP4_PASSES")}
    if (flags["PRIMUS_TURBO_GEMM_BACKEND"] != "flydsl" or flags["PRIMUS_TURBO_AUTO_TUNE"] != "1" or
            flags["FLUX_FP4_PASSES"] not in (None, "", "off")):
        raise RuntimeError("require PRIMUS_TURBO_GEMM_BACKEND=flydsl PRIMUS_TURBO_AUTO_TUNE=1 FLUX_FP4_PASSES=off")
    import torch
    from rocm_kernel_verifier.replay import verify_replay

    helper_file = inspect.getsourcefile(verify_replay)
    if str(torch.version.hip) != "7.17.26416" or str(torch.__version__) != "2.16.0a0+rocm10.2.0a20261020":
        raise RuntimeError(f"wrong torch/ROCm build: {torch.__version__}, HIP {torch.version.hip}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("require exactly one visible HIP GPU")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx950" or "MI355X" not in props.name.upper():
        raise RuntimeError(f"require MI355X/gfx950, got {props}")

    from primus_turbo import _build_info
    if _build_info.__git_commit__ != COMMIT:
        raise RuntimeError(f"wrong installed _build_info revision: {_build_info.__git_commit__}")
    paths = {}
    for name, expected in SOURCES.items():
        path = Path(importlib.import_module("primus_turbo." + name).__file__).resolve()
        if sha(path) != expected:
            raise RuntimeError(f"unrecognized installed source: {path}")
        paths[name] = str(path)
    mlp = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp4")
    stock = importlib.import_module("primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock")
    kernel = importlib.import_module("primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock")
    quant_dispatch = importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_quant_kernel")
    if quant_dispatch._implementation is not importlib.import_module("primus_turbo.flydsl.quantization.mxfp4_quant_kernel_stock"):
        raise RuntimeError("not the stock dual-quant generator")
    if (mlp.gemm_fp4_glu_quant_impl is not stock.gemm_fp4_glu_quant_impl or
            stock.gemm_mxfp4_glu_quant_flydsl_kernel is not kernel.gemm_mxfp4_glu_quant_flydsl_kernel or
            mlp.gemm_fp4_dglu_quant_impl is not stock.gemm_fp4_dglu_quant_impl or
            stock.gemm_mxfp4_dglu_quant_flydsl_kernel is not kernel.gemm_mxfp4_dglu_quant_flydsl_kernel):
        raise RuntimeError("not the old MLP's stock GLU/dGLU path")
    emit("provenance", commit=COMMIT, build_info_file=_build_info.__file__, build_info_sha256=sha(_build_info.__file__),
         build_time=_build_info.__build_time__, paths=paths, sha256=SOURCES, helper=str(helper_file), helper_sha256=sha(helper_file),
         torch=str(torch.__version__), hip=torch.version.hip, gpu=props.name, arch=props.gcnArchName, flags=flags)

    from primus_turbo.pytorch.core.low_precision import Float4QuantConfig, ScalingRecipe
    from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans

    device = torch.device("cuda:0")
    fp4, e8, bf16 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu, torch.bfloat16
    torch.manual_seed(SEED)
    rand = dict(device=device, dtype=bf16)
    x = torch.randn((T, H), **rand)
    w1 = torch.randn((2 * F, H), **rand) * 0.02
    w2 = torch.randn((H, F), **rand) * 0.02
    grad = torch.randn((T, H), **rand) * 1e-3
    cfg = Float4QuantConfig(use_gradient_sr=False)
    quant = dict(block_size=cfg.block_size, scale_rounding_mode=cfg.scale_rounding_mode,
                 scaling_recipe=ScalingRecipe(use_sr=False), scaling_recipe_for_trans=ScalingRecipe(use_rht=True, use_sr=False))
    xq = quantize_fp4_with_trans(x, fp4, cfg.granularity, **quant)[:2]
    w1q = mlp._quantize_weight(w1, None, cfg)[:2]
    del x, w1
    probs = mlp._probs_ones(T, device)
    l1 = mlp.gemm_fp4_glu_quant_impl(xq[0], xq[1], w1q[0], w1q[1], probs, bf16, False, False,
                                     cfg.scale_rounding_mode, "silu", None)[0]
    del xq, w1q
    gq = quantize_fp4_with_trans(grad, fp4, cfg.granularity, **quant)[:2]
    w2_col = mlp._quantize_weight(w2, None, cfg)[2:]
    del grad, w2

    def quiet():
        return mlp.gemm_fp4_dglu_quant_impl(gq[0], gq[1], w2_col[0], w2_col[1], l1, probs, bf16, False, False,
                                           cfg.scale_rounding_mode, "silu", None)

    warm = quiet()
    torch.cuda.synchronize()
    manifest = {}
    for name, tensor, shape, dtype in zip(NAMES, warm,
            ((T, F), (T, 2 * F // 32), (2 * F, T // 2), (2 * F, T // 32)), (fp4, e8, fp4, e8), strict=True):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
            raise RuntimeError(f"unexpected {name} layout: {tensor.shape}, {tensor.stride()}, {tensor.dtype}, {tensor.device}")
        manifest[name] = dict(shape=shape, stride=tensor.stride(), dtype=str(dtype), device=str(device))
    del tensor, warm
    emit("fixture", T=T, H=H, F=F, seed=SEED, outputs=manifest, warmup_calls=1, phase=phase, requested=repeats)

    main = torch.cuda.current_stream()
    if phase != "quiet":
        side = torch.cuda.Stream() if phase in ("all", "overlap") else main
        dst, src = [torch.ones(256 << 20, dtype=torch.uint8, device=device) for _ in range(2)]
        origin, add_start, add_end, op_start, op_end = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

    def check(condition):
        if condition == "quiet":
            return verify_replay(quiet, quiet, repeats=repeats), None
        load = side if condition == "overlap" else main
        dst.fill_(1)  # Same load inputs at the start of each phase.
        timing = {"measured": 0, "positive": 0}

        def run():
            origin.record(main)
            if condition == "overlap":
                load.wait_event(origin)  # Includes preparation and prior verifier reads.
            with torch.cuda.stream(load):
                add_start.record(load)
                for _ in range(32):
                    dst.add_(src)
                add_end.record(load)
            op_start.record(main)
            result = quiet()  # No host/stream join between queueing load and submitting dGLU.
            op_end.record(main)
            if condition == "overlap":
                main.wait_event(add_end)
            main.synchronize()  # Bounded trial; all producers complete before comparison/reuse.
            a0, a1, d0, d1 = [origin.elapsed_time(e) for e in (add_start, add_end, op_start, op_end)]
            intersection = max(0., min(a1, d1) - max(a0, d0))
            timing["measured"] += 1
            timing["positive"] += int(intersection > 0)
            timing["last_ms"] = dict(add=[a0, a1], dglu=[d0, d1], intersection=intersection)
            return result

        return verify_replay(quiet, run, repeats=repeats), timing

    return replay(phase, repeats, check)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="explicitly permit a real GPU run")
    parser.add_argument("--phase", default="all", choices=("all", "quiet", "serialized", "overlap"),
                        help="default: all three conditions on one frozen fixture and warm kernel")
    parser.add_argument("--repeats", type=int, default=2048, help="maximum probes (stops at first mismatch)")
    args = parser.parse_args(argv)
    if not args.run or args.repeats < 1:
        parser.error("GPU execution requires --run and a positive --repeats")
    try:
        return worker(args.phase, args.repeats)
    except Exception as exc:
        emit("abstain", phase=args.phase, reason=f"{type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
