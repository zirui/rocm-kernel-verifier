"""Run frozen single-device YAKK census fixtures on an isolated stock gfx950."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import types

FREEZES = {
    "3c46106f63398caefd412eacf5c14aaf2df3b4eecd467484b008dc6955ce009d",  # primary
    "4d3bdc13fd9fa7904ce4a56d2c89345204ec2857ca20870271d08c1490f21abf",  # supplement
}
SDK = "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel"
FAULT = re.compile(r"memory access fault|illegal (memory |address)|GPU (fault|reset|hang)|device-side assert|device lost|HSA_STATUS_ERROR_(EXCEPTION|INVALID_AGENT)|out of memory|no space left on device", re.I)


def load_bundle(bundle):
    freeze = (bundle / "FREEZE.sha256").read_bytes()
    digest = hashlib.sha256(freeze).hexdigest()
    if digest not in FREEZES:
        raise ValueError("unregistered census bundle")
    catalog = json.loads((bundle / "catalog.json").read_bytes())
    hashes = {name: h for h, name in (line.split() for line in freeze.decode().splitlines())}
    for name in ["catalog.json", *(f"{lane}/probes.py" for lane in catalog if lane != "plumbing")]:
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"changed frozen input: {name}")
    return digest, catalog


def worker(bundle, lane, index, expected, raw):
    import ctypes
    from importlib.metadata import version
    import random

    import numpy as np
    import torch
    import primus_turbo
    from rocm_kernel_verifier.screen import compare_screen_pair
    from .repro import PIN

    if (primus_turbo.__git_commit__ != PIN or version("primus-turbo") != "0.6.1.dev4" or
            str(torch.__version__) != "2.16.0a0+rocm10.2.0a20261020" or torch.version.hip != "7.17.26416" or
            version("flydsl") != "0.3.4.1" or version("amd-aiter") != "0.1.27" or torch.cuda.device_count() != 1):
        raise RuntimeError("requires the pinned stock build and exactly one visible GPU")
    gpu = torch.cuda.get_device_properties(0)
    if "MI355X" not in gpu.name.upper() or gpu.gcnArchName.split(":")[0] != "gfx950" or gpu.multi_processor_count != 256:
        raise RuntimeError("expected an unmasked stock MI355X/gfx950")
    hip = ctypes.CDLL("libamdhip64.so")
    bdf = ctypes.create_string_buffer(64)
    if hip.hipDeviceGetPCIBusId(bdf, len(bdf), 0):
        raise RuntimeError("could not identify HIP device")

    torch.cuda.set_per_process_memory_fraction(.25, device=0)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(1)
    np.random.seed(42)
    mark = ctypes.CDLL("librocprofiler-sdk-roctx.so.1").roctxMarkA
    mark.argtypes, mark.restype = [ctypes.c_char_p], None
    calls = []

    def call(tag, thunk):
        begin, end = (f"CENSUS_{name}_{len(calls)}" for name in ("BEGIN", "END"))
        torch.cuda.synchronize()
        mark(begin.encode())
        value = thunk()
        torch.cuda.synchronize()
        mark(end.encode())
        devices = [str(t.device) for t in torch.utils._pytree.tree_leaves(value) if isinstance(t, torch.Tensor)]
        calls.append(dict(tag=str(tag), begin=begin, end=end, devices=devices))
        return value

    screenlib = types.ModuleType("screenlib")
    screenlib.pair = compare_screen_pair
    sys.modules["screenlib"] = screenlib
    fixture = runpy.run_path(str(bundle / lane / "probes.py"))
    case = fixture["CASES"][index]
    if json.loads(json.dumps(case)) != expected:
        raise ValueError("fixture disagrees with frozen catalog row")
    try:
        result = fixture["run"](case, call)
        json.dumps(result, allow_nan=False)
    except Exception as exc:
        result = dict(status="unsupported" if isinstance(exc, NotImplementedError) else "runtime_error",
                      reason=f"{type(exc).__name__}: {exc}")
    raw.write_text(json.dumps(dict(pid=os.getpid(), pci=bdf.value.decode().lower(), seed=42, calls=calls,
                                   verifier=hashlib.sha256(Path(sys.modules[compare_screen_pair.__module__].__file__).read_bytes()).hexdigest(),
                                   result=result), allow_nan=False))


def check_dispatch(trace, raw, case):
    """Admit only case-specific dispatch inside every original marked scope."""
    tables, hashes = {}, {}
    for name in ("agent_info", "marker_api_trace", "kernel_trace"):
        path, = trace.rglob(f"{raw['pid']}_{name}.csv")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as stream:
            tables[name] = list(csv.DictReader(stream))
    gpu, = [r for r in tables["agent_info"] if r["Agent_Type"] == "GPU"]
    loc = int(gpu["Location_Id"])
    pci = f"{int(gpu['Domain']):04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7}"
    if (gpu["Name"], gpu["Cu_Count"], gpu["Product_Name"], pci) != ("gfx950", "256", "AMD Instinct MI355X", raw["pci"]):
        raise ValueError("trace device does not match the candidate")
    agent, pid = "Agent " + gpu["Logical_Node_Id"], str(raw["pid"])
    markers = tables["marker_api_trace"]
    if any(r["Process_Id"] != pid for r in markers):
        raise ValueError("marker PID changed")
    patterns = case["kernel_re"]
    patterns = [patterns] if isinstance(patterns, str) else patterns
    if not patterns or any(re.search(p, v) for p in patterns for v in ("", "kern", "kernel", "_kernel", "k_fn", "k_fn_0", "elementwise_kernel")):
        raise ValueError("need case-specific compute symbols")
    if not {"base", "probe"} <= {call["tag"] for call in raw["calls"]}:
        raise ValueError("missing base or probe markers")
    scopes, last_end = [], 0
    for call in raw["calls"]:
        if call["devices"] and not any(d.startswith("cuda:") for d in call["devices"]):
            raise ValueError("candidate returned only CPU tensors")
        lo, = [r for r in markers if r["Function"] == call["begin"]]
        hi, = [r for r in markers if r["Function"] == call["end"]]
        start, end = int(lo["End_Timestamp"]), int(hi["Start_Timestamp"])
        if not last_end < start < end or lo["Thread_Id"] != hi["Thread_Id"]:
            raise ValueError("invalid candidate marker interval")
        last_end = end
        rows = [r for r in tables["kernel_trace"] if int(r["End_Timestamp"]) >= start and int(r["Start_Timestamp"]) <= end]
        if len({r["Dispatch_Id"] for r in rows}) != len(rows) or any(
            r.get("Process_Id", pid) != pid or r["Kind"] != "KERNEL_DISPATCH" or r["Agent_Id"] != agent or
            not start <= int(r["Start_Timestamp"]) <= int(r["End_Timestamp"]) <= end for r in rows
        ):
            raise ValueError("foreign, duplicate, or overlapping dispatch")
        hits = [[r for r in rows if re.search(p, r["Kernel_Name"])] for p in patterns]
        count = len({r["Dispatch_Id"] for matches in hits for r in matches})
        if not all(hits) or count < case.get("kernel_min_dispatches", 1):
            raise ValueError(f"missing expected native compute in {call['tag']}")
        # Preserve full CSVs and hashes; don't copy every autotune dispatch into stdout.
        symbols = sorted({r["Kernel_Name"] for matches in hits for r in matches})
        scopes.append(dict(tag=call["tag"], matches=count, symbols=symbols))
    return dict(sha256=hashes, scopes=scopes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("cases", nargs="+", help="Frozen lane:index selectors")
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    freeze, catalog = load_bundle(args.bundle.resolve())
    selections = []
    for item in args.cases:
        m = re.fullmatch(r"([a-z]+):([0-9]+)", item)
        if not m or m[1] == "plumbing" or m[1] not in catalog or int(m[2]) >= len(catalog[m[1]]):
            parser.error(f"invalid science case: {item}")
        selections.append((m[1], int(m[2])))
    if len(set(selections)) != len(selections):
        parser.error("duplicate case")
    if len(selections) == 1 and os.getenv("RKV_CENSUS_WORKER"):
        lane, index = selections[0]
        return worker(args.bundle, lane, index, catalog[lane][index], Path(os.environ["RKV_CENSUS_WORKER"]))

    batch = Path(tempfile.mkdtemp(prefix="census-"))
    print(json.dumps(dict(event="census_batch", scratch=str(batch), freeze=freeze, selected=args.cases)), flush=True)
    env = os.environ | dict(ROCM_PATH=SDK, ROCM_HOME=SDK, LD_LIBRARY_PATH=f"{SDK}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
                            GPU_ARCHS="gfx950", PYTHONHASHSEED="42", PYTHONNOUSERSITE="1", MKL_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1", AITER_META_DIR="/opt/venv/lib/python3.12/site-packages/aiter_meta")
    for lane, index in selections:
        case = catalog[lane][index]
        row = batch / f"{lane}-{index}"
        row.mkdir()
        raw, trace = row / "raw.json", row / "trace"
        env.update(RKV_CENSUS_WORKER=str(raw), AITER_JIT_DIR=str(batch / "aiter"), FLYDSL_CACHE_DIR=str(batch / "flydsl"),
                   TORCH_EXTENSIONS_DIR=str(batch / "extensions"), TRITON_CACHE_DIR=str(batch / "triton"))
        command = ["timeout", "--kill-after=7s", "180s", f"{SDK}/bin/rocprofv3", "--kernel-trace", "--marker-trace",
                   "--output-format", "csv", "-d", str(trace), "--", sys.executable, "-Bu", "-m", "examples.primus.census",
                   str(args.bundle.resolve()), f"{lane}:{index}", "--run"]
        with (row / "worker.log").open("w") as log:
            rc = subprocess.run(command, cwd=batch, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        text = (row / "worker.log").read_text(errors="replace")
        report = dict(event="census_case", freeze=freeze, lane=lane, index=index, id=case["id"], profiler_exit=rc)
        dangerous = bool(FAULT.search(text)) or rc < 0 or rc >= 128
        if dangerous or rc or not raw.is_file():
            report.update(status="runtime_error", reason="worker/profiler did not complete normally", log_tail=text[-1200:])
        else:
            record = json.loads(raw.read_bytes())
            numeric = record["result"]
            dangerous = bool(FAULT.search(numeric.get("reason", "")))
            report.update(status=numeric["status"], numeric=numeric, verifier=record["verifier"])
            if not dangerous and numeric["status"] in ("pass", "fail"):
                try:
                    report["dispatch"] = check_dispatch(trace, record, case)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    report.update(status="unverified-dispatch", reason=str(exc))
        print(json.dumps(report | {"hard_stop": dangerous}, allow_nan=False), flush=True)
        if dangerous or rc == 124:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
