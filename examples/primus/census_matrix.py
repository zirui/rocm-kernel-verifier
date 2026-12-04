"""Freeze and inspect the complete Primus-Turbo census key ledger (CPU only)."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

INPUTS = {
    "inventory/reconciliation/contracts.csv": "b97ac3c12b77083a9a001b680ad4a82d56c270b43ee47e1ec4e1c474fdf78fda",
    "matrix.json": "66709170917762f39e91ef719c348b34d75a9c14af3a0352a1e1dc9d447a4c11",
    "matrix-supplement.json": "9c35b2605ceb3871b11e53be0c3af2944b31fb22bda0bfbddebc54e5f934b161",
    "overlay.csv": "12c517c62232f1c5adee1fc5f4b143875af9c4be2a2d21e89ed1f49c75033fec",
    "peer_keys.csv": "fa7dd3eddbc6493040d86a34521ba862249d44c5b6a967abb3628fff6ec26479",
}
MATRIX = Path(__file__).with_name("census-keys.tsv")
COLUMNS = ("key", "historical", "framework", "topology", "peer_plan", "min_hosts", "min_world", "primary", "supplement")


def freeze(root, overlay, peer_keys):
    from .census import load_bundle

    paths = [root / p for p in list(INPUTS)[:3]] + [overlay, peer_keys]
    for path, sha in zip(paths, INPUTS.values(), strict=True):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"not the frozen matrix input: {path}")
    with paths[0].open() as f:
        contracts = list(csv.DictReader(f))
    with overlay.open() as f:
        history = {r["key"]: r["final_outcome"] for r in csv.DictReader(f)}
    with peer_keys.open() as f:
        peers = {r["key"]: r for r in csv.DictReader(f)}
    if len(contracts) != 922 or {r["key"] for r in contracts} != history.keys() or len(peers) != 94 or not peers.keys() <= history.keys():
        raise ValueError("contract, historical and topology key sets disagree")
    primary_rows = json.loads(paths[1].read_bytes())["fixtures"]
    sup_rows = json.loads(paths[2].read_bytes())["fixtures"]
    _, catalog = load_bundle(root / "ops/package-mxvh6dps")
    sup_ids = {c["id"]: f"{lane}:{i}" for lane, cases in catalog.items() for i, c in enumerate(cases)}
    primary, supplemental = defaultdict(list), defaultdict(list)
    for row in sorted(primary_rows, key=lambda r: r["status"] not in ("pass", "fail")):
        for key in row["frontend_keys"]:
            primary[key].append(f"{row['lane']}:{row['index']}")
    for row in sorted(sup_rows, key=lambda r: r["status"] not in ("pass", "fail")):
        for key in row["keys"]:
            supplemental[key].append(sup_ids[row["case"]["id"]])
    for row in contracts:
        key = row["key"]
        peer = peers.get(key)
        yield (key, history[key], row["framework"], row["topology"],
               peer["rank_plan"] if peer else "local", peer["min_hosts"] if peer else "1", peer["min_world"] if peer else "1",
               ";".join(primary[key]) or "-", ";".join(supplemental[key]) or "-")


def read_matrix(path):
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 922 or len({r["key"] for r in rows}) != 922:
        raise ValueError("expected exactly 922 unique contracts")
    return rows


def local_plan(rows):
    selected = {}
    for row in sorted(rows, key=lambda r: r["historical"] != "discrepant_only"):
        if row["peer_plan"] != "local" or row["framework"] == "jax":
            continue
        for lane in ("primary", "supplement"):
            for handle in row[lane].split(";"):
                if handle != "-":
                    selected.setdefault((lane, handle), None)
    return list(selected)


def report(rows, results):
    handles = defaultdict(list)
    for row in rows:
        if row["peer_plan"] != "local" or row["framework"] == "jax":
            continue
        for bundle in ("primary", "supplement"):
            for handle in row[bundle].split(";"):
                if handle != "-":
                    handles[bundle, handle].append(row["key"])
    seen = defaultdict(set)
    for rec in results:
        lane = rec["lane"]
        keys = handles[rec["bundle"], f"{lane}:{rec['index']}"]
        for key in keys:
            state = "inconclusive"
            if rec["status"] in ("pass", "fail") and rec.get("profiler_exit") == 0 and rec.get("dispatch"):
                state = rec["status"]
                if len(keys) > 1 and lane in ("dense", "grouped"):
                    direction = key.split("/")[3]
                    names = {"dense": {"dgrad": "dA", "wgrad": "dB"}, "grouped": {"dgrad": "dx", "wgrad": "dw"}}
                    comp = rec["numeric"].get("components", {}).get(names[lane].get(direction))
                    if comp and comp["resolvable_changes"]:
                        state = "fail" if any(comp["errors"].values()) else "pass"
                    else:
                        state = "inconclusive"
                elif state == "fail" and len(keys) > 1:
                    state = "inconclusive"  # Do not propagate a component failure to every mapped key.
            seen[key].add(state)
    counts = Counter()
    for row in rows:
        statuses = seen[row["key"]]
        state = ("mixed" if {"pass", "fail"} <= statuses else "discrepancy_observed" if "fail" in statuses else
                 "pass" if "pass" in statuses else "inconclusive" if statuses else "not_run")
        counts[state] += 1
        yield row["key"], row["historical"], state
    print(json.dumps(counts, sort_keys=True), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("freeze")
    for name in ("root", "overlay", "peer_keys"):
        source.add_argument(name, type=Path)
    commands.add_parser("local-plan")
    commands.add_parser("results").add_argument("jsonl", type=Path, help="Normalized records from qualified, closed launches only")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if args.command == "freeze":
        out.writerow(COLUMNS)
        out.writerows(freeze(args.root, args.overlay, args.peer_keys))
    elif args.command == "local-plan":
        out.writerows(local_plan(read_matrix(MATRIX)))
    else:
        out.writerow(("key", "historical", "fresh"))
        with args.jsonl.open() as f:
            out.writerows(report(read_matrix(MATRIX), map(json.loads, f)))


if __name__ == "__main__":
    main()
