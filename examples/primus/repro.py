"""Run one historical paired fixture against the installed stock Primus-Turbo."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

PIN = "de8fa6ca7f4986334070d5ee62beee07552f8ad8"

# Hashes of stock native libraries from the B-pair registration and the relevant source blobs.
STOCK = {
    "pytorch/_C.cpython-312-x86_64-linux-gnu.so": "780d82576afc13af27edffcb7b3849c1c82ca152ff818ed2270f8e1937ee9ae1",
    "lib/libprimus_turbo_kernels.so": "07451a8fc6a3712315a09bb20520f0b09491b0b12081510967731ea1c37d7289",
    "pytorch/ops/grouped_gemm.py": "1f89584056c8725cff7570433224ebeea1e2b91d97557b0d749f8c289e712f73",
    "pytorch/kernels/grouped_gemm/grouped_gemm_impl.py": "42b63e95e582cb9831eeaae452fbf7bb6a344c6373f6af9593c93eac62adf4d0",
    "pytorch/ops/gemm_fp8.py": "eb20056c5cebc209c9deaae91ecef551d2678c46bebb09aae9dab89a21131a2f",
    "pytorch/kernels/gemm/gemm_fp8_impl.py": "e54d93468db9322bcc6742641fcd37e2a702e0056a88da11f56051315a00a0c6",
    "pytorch/ops/normalization.py": "a67a8f58c2297c653bf8c562268d5514fbebf823b2489fe29cf568eb096e8ad9",
    "pytorch/ops/quantization.py": "7efbf5565a6b0cc38211f8844c2ebedbe73b94e55f2989e9d3ba848e4df9434d",
    "flydsl/quantization/mxfp4_quant_kernel.py": "5cdcd9a49e82457c7e47371279286a56f058c80ffb82daf9a5d0c46cfc8b8eee",
}


def classify(controls, clean, signature):
    if not controls:
        return "control_failed", 2
    if clean:
        return "no_witness", 0
    return ("historical_signature", 1) if signature else ("unexpected_numerical_signature", 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["GROUPED-01", "DENSE-CK-HYBRID-01", "NORM-FP4-01"])
    parser.add_argument("--run", action="store_true", required=True, help="explicitly permit the GPU experiment")
    args = parser.parse_args()
    try:
        import torch
        import primus_turbo
        from . import dense, grouped, norm

        if primus_turbo.__git_commit__ != PIN or version("primus-turbo") != "0.6.1.dev4":
            raise RuntimeError("requires the original de8fa6ca Primus-Turbo build")
        if (str(torch.__version__) != "2.16.0a0+rocm10.2.0a20261020" or torch.version.hip != "7.17.26416"
                or version("flydsl") != "0.3.4.1" or version("amd-aiter") != "0.1.27" or torch.cuda.device_count() != 1):
            raise RuntimeError("requires one visible GPU in the pinned ROCm environment")
        gpu = torch.cuda.get_device_properties(0)
        if "MI355X" not in gpu.name.upper() or gpu.gcnArchName.split(":")[0] != "gfx950" or gpu.multi_processor_count != 256:
            raise RuntimeError("expected a 256-CU MI355X/gfx950")
        for file, digest in STOCK.items():
            with (Path(primus_turbo.__file__).resolve().parent / file).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"installed file does not match original: {file}")
        print(json.dumps(dict(case=args.case, commit=PIN, sha256=STOCK, package=primus_turbo.__file__, gpu=gpu.name,
                              torch=str(torch.__version__), hip=torch.version.hip)), flush=True)
        run = {"GROUPED-01": grouped.run, "DENSE-CK-HYBRID-01": dense.run, "NORM-FP4-01": norm.run}[args.case]
        controls, clean, signature, details = run()
        verdict, code = classify(controls, clean, signature)
        print(json.dumps(dict(case=args.case, outcome=verdict, controls_ok=controls, measurements=details), allow_nan=False))
        return code
    except Exception as exc:
        print(json.dumps(dict(case=args.case, outcome="execution_error", reason=f"{type(exc).__name__}: {exc}")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
