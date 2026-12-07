# Primus-Turbo YAKK census

The census counts **922 unique source contracts** on stock Primus-Turbo [`de8fa6ca`](https://github.com/AMD-AGI/Primus-Turbo/tree/de8fa6ca7f4986334070d5ee62beee07552f8ad8), not 922 binaries or 922 fixture launches. The [frozen key ledger](../../examples/primus/census-keys.tsv) retains the historical result and links the original full-contract fixtures. The [Evox census archive](https://github.com/zirui/evox/tree/321163989ad16bcc5f23778711dd3d654c679530/archive/yakk) ended with 803 passing keys, 19 discrepant keys, and 100 unscored. Those are **historical** scores, not results inherited by this rerun. [AMA-354](AMA-354.md) uses a different Primus version and does not count toward the 922.

## 014 → 063 continuation — 2026-12-07

**All 19 historically discrepant keys now have fresh evidence from their exact frozen fixtures.** The 014 campaign closed 14 batches (262 distinct fixtures); the timed-out fifteenth batch is excluded in full. The nine missing keys were all hipBLASLt grouped cases. On 063, each was run in two separate, device-isolated batches, one per MI355X. All nine failed on both cards: the forward cases returned `out[127,184] = 0`, and the backward cases returned `dx[127,189] = 0`, where the reference is `1`. The FP8 quantizer control passed on both cards. These are additional variants of `GROUPED-01`, not new defect families.

The [fresh per-key snapshot](results-20261207.tsv) combines closed 014 launches and the first three closed 063 launches: **275 distinct fixtures; 273 passing keys, 19 observed discrepancies, 58 inconclusive, 572 not run**. The [exact finding replays](known-replays.jsonl) retain per-component counts, dispatch-trace digests, and guest-log digests. The stock `de8fa6ca` fixture, oracle and tolerance are unchanged; raw profiler CSVs remain in run scratch, while stdout now stores compact dispatch summaries. The broader single-device sweep was still in progress at this snapshot. This is not full-census completion. [AMA-354](AMA-354.md) retains its separate dev26 results from 014.

## First 014 checkpoint — 2026-12-04

Two closed single-GPU launches (pilot and first batch) produced **20 traced observations on 14 distinct original fixtures**. The [checkpoint records](checkpoint.jsonl) retain per-output error counts, witness coordinates, profiler CSV digests, and whole guest-log digests. When projected onto the 922 keys, this checkpoint has **9 pass, 10 observed discrepancies matching historical keys, 2 inconclusive, and 901 not run**. These are checkpoint numbers, not a final sweep result. Six fixtures were exercised in both launches; the other eight have one observation at this checkpoint.

| Finding | Fresh witness from the frozen census |
|---|---|
| `GROUPED-01`: hipBLASLt selects a wrong weight slot after an empty expert | `grouped:188` gives `out[127,184] = 0` instead of `1`. `grouped:10` gives `dx[127,189] = 0` instead of `1`, with base/probe/delta errors `2/2/1`; its `dw` remains correct. Other exercised forward and backward variants show the same empty-expert signature. |
| `DENSE-CK-HYBRID-01`: CK blockwise mixed FP8 returns NaN gradients | `dense:283` (BF16) and `dense:289` (FP16) have 1,024 wrong `dA` and 2,048 wrong `dB` elements per phase; the first `dA[0,17]` is NaN instead of 0. CK/E5M2 controls `dense:281` and `dense:287` pass. |
| `NORM-FP4-01`: fused RMSNorm column path misses the gain | `elementwise:178` gives decoded column `[32,0] = 6` instead of `7` in the base phase, with 1,024 column delta errors and no row errors. This is the original census fixture; the separate [sign fixture](../../examples/primus/norm.py) uses different inputs and has a different witness. |

The [19-key historical finding index](historical-findings.tsv) comes from the Evox archive (MIT notice in [`licenses/evox-MIT.txt`](../../licenses/evox-MIT.txt)). Nine of those keys were still missing at this checkpoint; see the 063 continuation above. A failing gradient component does not fail its sibling; if the fixture-to-component projection isn't explicit, keep the sibling inconclusive. New discrepancy observations require their own cold replay and adjudication before being called new defects.

## Rerun the frozen fixtures

Keep the population in this directory and the scanner in `examples/`; neither is needed to use the verifier library. The original recipe packs are external inputs, not installed from this repo. Use `ops/package-ozuq6_76` and `ops/package-mxvh6dps` from the original census receipt (`yakk-gfx950-census-20261125T093917Z-TSrJedRE` in the internal research archive). Each pack supplies `FREEZE.sha256`, `catalog.json`, and the lane `probes.py` files. Stage those files read-only, and verify the source pack first with `sha256sum -c FREEZE.sha256`. The scanner also checks the registered seal, catalog and probe hashes before loading a recipe. It uses the original candidate, reference, seed, tolerance and marker scopes; only the paired comparison is supplied by this repository's `compare_screen_pair`.

In a qualified, isolated, **single visible MI355X**, with the pinned dev4 stack and ROCprofv3 installed:

```sh
python -m examples.primus.census /path/to/frozen/primary quant:0 grouped:188 --run
python -m examples.primus.census /path/to/frozen/supplement dense:0 --run
```

Each fixture executes in a fresh process. Admission requires a complete paired report and PID-bound, same-device, case-specific GPU dispatches inside the base/probe marker intervals. Keep stdout, scientific/container exits, trace CSVs, and device teardown/postflight. A timeout, missing trace, incompatible backend, or incomplete checkout is not a numerical failure. Keep an independent repeat for a discrepancy. The operator still owns device isolation and the pre/post checks.

```sh
python -m examples.primus.census_matrix local-plan
python -m examples.primus.census_matrix results docs/primus-yakk/checkpoint.jsonl > fresh.tsv
```

`local-plan` lists the **1,362 primary and 48 supplemental** frozen fixture IDs that cover at least one non-JAX local key. More than one fixture may map to a key; a fixture can also cover more than one key. `results` accepts normalized records from qualified, closed launches, each labeled with its bundle. It reports fresh and historical statuses in separate columns. Operator receipts are kept with the individual campaigns; AMD profiler CSVs stay in the run scratch named in the corresponding guest log.

## What is still needed for a full rerun

The current single-device runner does not replay the 94 peer contracts, including 45 historically valid two-rank results that need real two-device runners and fresh evidence. Four ring contracts need four same-host cards; neither two-card allocation can substitute. The 76 JAX contracts (25 of them peer) need a matching ROCm/PJRT/Primus FFI build, not the Torch image. ODC and internode DeepEP require their own runtime and transport qualification. The original stock default FP16 MXFP4 selector was also unqualified for three local keys. One local non-JAX key (`Buffer.get_dispatch_layout`) needs its later lifecycle fixture, not a single-device lower-level approximation. See the [historical residual ledger](https://github.com/zirui/evox/blob/321163989ad16bcc5f23778711dd3d654c679530/archive/yakk/history/YAKK_TODO.md) for the pinned feasibility and evidence requirements. No resource or build substitution is reflected as a pass.
