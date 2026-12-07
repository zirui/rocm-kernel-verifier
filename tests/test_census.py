from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import pytest
import torch

from examples.primus.census import check_dispatch, load_bundle
from examples.primus.census_matrix import MATRIX, local_plan, read_matrix, report
from rocm_kernel_verifier.screen import compare_screen_pair


def test_census_uses_frozen_denominator_and_separate_batches():
    rows = read_matrix(MATRIX)
    assert Counter(r["historical"] for r in rows) == {"pass_only": 803, "discrepant_only": 19, "no_valid_score": 100}
    assert sum(r["peer_plan"] != "local" for r in rows) == 94
    assert sum(r["framework"] == "jax" for r in rows) == 76
    plan = local_plan(rows)
    assert len(set(plan)) == len(plan)
    assert Counter(bundle for bundle, _ in plan) == {"primary": 1362, "supplement": 48}


def test_case_cannot_claim_unrelated_contract_or_score_unproved_dispatch():
    rows = [r for r in read_matrix(MATRIX) if "grouped:10" in r["primary"].split(";")]
    grad = {"resolvable_changes": 1, "errors": {"base": 1, "probe": 1, "delta": 1}}
    wgrad = {"resolvable_changes": 1, "errors": {"base": 0, "probe": 0, "delta": 0}}
    rec = dict(bundle="primary", lane="grouped", index=10, status="fail", profiler_exit=0,
               numeric=dict(components=dict(dx=grad, dw=wgrad)))
    assert {state for _, _, state in report(rows, [rec])} == {"inconclusive"}
    rec["dispatch"] = {"scopes": [{"tag": "base"}, {"tag": "probe"}]}
    assert {key.split("/")[3]: state for key, _, state in report(rows, [rec])} == {
        "dgrad": "discrepancy_observed", "wgrad": "pass"}
    assert {state for _, _, state in report(rows, [rec | {"profiler_exit": 124}])} == {"inconclusive"}
    assert {state for _, _, state in report(rows, [])} == {"not_run"}


def test_screen_preserves_tolerances_and_forbidden_changes():
    base = torch.tensor([2., 0.])
    probe = torch.tensor([4., 0.])
    good = compare_screen_pair(base + .01, probe - .01, base, probe, atol=.015)
    assert good["status"] == "pass"  # Delta deviation isn't independently held to one phase's budget.
    bad = compare_screen_pair({"v": base}, {"v": probe + torch.tensor([0., .125])}, {"v": base}, {"v": probe}, atol={"v": .015})
    assert bad["status"] == "fail"
    assert bad["components"]["v"]["errors"] == {"base": 0, "probe": 1, "delta": 1}
    assert bad["first"]["coordinate"] == [1]
    assert compare_screen_pair(base, probe, base, base, atol=10)["status"] == "abstain"
    assert compare_screen_pair(base, probe, base, torch.full_like(probe, float("nan")))["status"] == "abstain"


def test_unregistered_fixture_bundle_is_refused(tmp_path):
    (tmp_path / "FREEZE.sha256").write_text("not a registered freeze\n")
    with pytest.raises(ValueError, match="unregistered"):
        load_bundle(tmp_path)


def test_dispatch_must_match_both_scopes_and_minimum_hits(tmp_path):
    pid = 12
    agent = [dict(Agent_Type="GPU", Location_Id="24", Domain="3", Name="gfx950", Cu_Count="256",
                  Product_Name="AMD Instinct MI355X", Logical_Node_Id="1")]
    markers = [dict(Process_Id="12", Thread_Id="12", Function=k, Start_Timestamp=t, End_Timestamp=t + 1)
               for k, t in (("b0", 5), ("e0", 20), ("b1", 22), ("e1", 35))]
    kernels = [dict(Process_Id="12", Agent_Id="Agent 1", Dispatch_Id=i, Kind="KERNEL_DISPATCH",
                    Start_Timestamp=t, End_Timestamp=t + 2, Kernel_Name="primus_named_kernel") for i, t in ((1, 9), (2, 26))]
    for name, rows in (("agent_info", agent), ("marker_api_trace", markers), ("kernel_trace", kernels)):
        with (tmp_path / f"{pid}_{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    raw = dict(pid=pid, pci="0003:00:03.0", calls=[dict(tag="base", begin="b0", end="e0", devices=["cuda:0"]),
                                                   dict(tag="probe", begin="b1", end="e1", devices=["cuda:0"])])
    trace = check_dispatch(tmp_path, raw, dict(kernel_re=["primus_named_kernel", "named_kernel"]))
    assert trace["scopes"] == [dict(tag=tag, matches=1, symbols=["primus_named_kernel"]) for tag in ("base", "probe")]
    with pytest.raises(ValueError, match="missing expected native compute"):
        check_dispatch(tmp_path, raw, dict(kernel_re="primus_named_kernel", kernel_min_dispatches=2))


def test_independent_replay_index_covers_every_exact_historical_key():
    docs = Path(__file__).resolve().parents[1] / "docs/primus-yakk"
    ledger = docs / "historical-findings.tsv"
    with ledger.open() as f:
        expected = {}
        for row in csv.DictReader(f, delimiter="\t"):
            index, component = row["historical_validation_case"].split(":")
            key = row["key"]
            expected[key] = (f"{key.split('/')[0]}:{index}", "col" if component == "column_mxfp4" else component)
    header, *cases = map(json.loads, (docs / "independent-replays.jsonl").read_text().splitlines())
    manifest = header["manifest"]
    assert manifest["schema"] == 1 and manifest["historical_findings_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    assert manifest["primus_commit"] == "de8fa6ca7f4986334070d5ee62beee07552f8ad8" and manifest["seed"] == 42
    assert len({r["screen_sha256"] for r in manifest["verifier_revisions"].values()}) == 1
    rows = [(key["key"], (c["selector"], key["component"])) for c in cases for key in c["keys"]]
    assert len(rows) == 19 and dict(rows) == expected
    assert len(cases) == len({c["selector"] for c in cases}) == 17
    assert len({c["replay"]["container_sha256"] for c in cases}) == 17
    assert len({c["replay"]["guest_log_sha256"] for c in cases}) == 17
    assert len({c[role]["run_id"] for c in cases for role in ("first", "replay")}) == 34
    assert len({c[role]["dispatch"]["csv_sha256"]["kernel_trace"] for c in cases for role in ("first", "replay")}) == 34
    admitted = {c[role]["host_log_sha256"] for c in cases for role in ("first", "replay")}
    excluded, = manifest["excluded_attempts"]
    assert excluded["selector"] == "dense:289" and excluded["reason"] == "postflight_vram_mismatch"
    assert excluded["counted"] is False and excluded["host_log_sha256"] not in admitted

    for case in cases:
        first, replay = case["first"], case["replay"]
        assert first["role"] == "first" and replay["role"] == "independent_replay" and replay["batch_size"] == 1
        assert all(first[field] != replay[field] for field in ("container_sha256", "guest_log_sha256", "case_record_sha256"))
        assert replay["revision"] == "pinned_063" and replay["dispatch"]["validation"] == "raw_trace_rechecked"
        assert replay["dispatch"]["guest_pid"] > 0
        assert first["signature"] == replay["signature"]
        for run in (first, replay):
            assert run["numeric_status"] == "fail" and run["profiler_exit"] == 0
            assert run["closure"] == dict(container_exit=0, transport_exit=0, removed=True, idle_samples=4)
            assert {s["tag"] for s in run["dispatch"]["scopes"]} >= {"base", "probe"}
            assert all(s["matches"] >= s["symbol_count"] > 0 and s["symbol_prefixes"] for s in run["dispatch"]["scopes"])
            digests = [case["catalog_row_sha256"], *(run[k] for k in ("run_id", "container_sha256", "host_log_sha256", "guest_log_sha256")),
                       *run["dispatch"]["csv_sha256"].values(), *(s["symbols_sha256"] for s in run["dispatch"]["scopes"])]
            assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in digests)
            identity = json.dumps([run["container_sha256"], case["selector"]], separators=(",", ":"))
            assert run["run_id"] == hashlib.sha256(identity.encode()).hexdigest()
        signature = replay["signature"]
        witness = signature["first"]
        coordinate, expected_value, observed_value = {
            "out": ([127, 184], 1, 0), "dx": ([127, 189], 1, 0),
            "dA": ([0, 17], 0, "nan"), "col": ([32, 0], 7, 6),
        }[witness["component"]]
        assert (witness["check"], witness["coordinate"], witness["predicted"], witness["observed"]) == (
            "base", coordinate, expected_value, observed_value)
        for key in case["keys"]:
            component = key["component"]
            counts = {"out": (2, 2, 1), "dx": (2, 2, 1), "dA": (1024,) * 3, "dB": (2048,) * 3, "col": (32, 1056, 1024)}[component]
            assert signature["components"][component]["errors"] == dict(zip(("base", "probe", "delta"), counts, strict=True))
        if case["selector"].startswith("dense:"):
            assert signature["native_snr_db"] == {phase: {"dA": "nan", "dB": "nan"} for phase in ("base", "probe")}
        if "dw" in signature["components"]:
            assert not any(signature["components"]["dw"]["errors"].values())
        if "col" in signature["components"]:
            assert signature["components"]["cs"]["errors"] == dict(base=16, probe=24, delta=8)
