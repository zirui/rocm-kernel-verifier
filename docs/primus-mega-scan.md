# Primus-Turbo mega kernel scan — 2026-12-15

**Two confirmed handoff failures on gfx950, not two observed device faults.** BF16 rounds T up on the first call; MXFP8 instead retains a previous call's T. A cold test at T=127 distinguishes them. Neither failing consumer was launched. A timeout in a separate collective test is inconclusive.

## Follow-up: complete gfx950 device-entry scan

At the same pin, node 218 dispatched **all 30 target kernel symbols on both MI355X ranks**. The [per-symbol ledger](primus-gfx950-launches.tsv) maps each source to the run where its exact `.kd` name appeared as a GPU event in both rank profiles. Counts: BF16 MoE 6, MXFP8 MoE 13, bias backward 3, Mega Attention 4, adjacent collective GEMMs 4. There are 29 launchable definition sites: the attention copy factory emits two directions; Triton's `_tile_rows_valid` is an inline helper, not a launch. gfx1250 is excluded. Coverage is at least one real invocation per entry, **not** all launch shapes, tunings, or EP sizes.

The biased, peer-routed EP2 backward fixture checked seven components per rank against dense PyTorch: output, dX, d(routing weight), dW1, dW2, db1 and db2. All passed; BF16 max absolute error was zero for this input. MXFP8 used `atol=0.001, rtol=0.12`; the largest absolute difference was 0.375 on dW1. The scope is the composed op; this does not independently prove every helper's values. Separate upstream attention and collective cases passed their reference checks with the target kernels visible in the profiles.

**A2A→GEMM follow-up:** the isolated launch and the `num_push=4` and `32` controls passed. The full CP2 quick suite, instrumented only to print case starts, hit a 120-second timeout; a subsequent warm run with a 460-second budget finished all cases and returned 0. Thus the earlier timeouts are not counted as a defect, nor is warm success a guarantee about cold progress. No additional confirmed defects in this scan.

To reproduce on two visible gfx950 GPUs, include the pinned Primus checkout **and its tests** on `PYTHONPATH` in the previously documented environment. Run each mode in fresh processes:

```sh
export FLYDSL_AUTOTUNE=0
for mode in bf16 fp8; do torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_backward "$mode" || exit 1; done
for mode in attention collective a2a_gemm; do torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_collectives "$mode" || exit 1; done
```

Full rank profiles (unique GPU event names), numerical verdicts, quick-suite logs and exit codes: `/shared_nfs/zirui/tmp/rkv-launch-1QTw7uKm/`. SHA-256 of `RECEIPTS.sha256`: `75b3ddda761e00728893ca167d80c1dda2fe9a40c9ac4394407147000a9dc76d`. Only physical GPUs 6–7 were exposed. FLUX remained running on 0–5.

## Initial inventory and coverage (before the follow-up)

Pin: [`c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0`](https://github.com/AMD-AGI/Primus-Turbo/tree/c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0). Scope: all tracked production paths named `mega` (57 files including host wrappers, layout code and tile helpers), plus the adjacent four single-launch collective GEMMs. This is a source inventory, **not** a count of independent defects, compiled variants, or tested launches. To list every named definition, including epoch bumps and helpers, in the upstream checkout:

```sh
rev=c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0
git ls-tree -r --name-only "$rev" -- primus_turbo | grep -i mega
git grep -nE '^ *@(flyc\.kernel|triton.jit)' "$rev" -- 'primus_turbo/*mega*' 'primus_turbo/flydsl/fused_collective_gemm/*'
```

| Source family (definition sites) | Task boundaries scanned | Evidence on 218 |
|---|---|---|
| `flydsl/mega/bf16` (6) | Prologue → dispatch/FC1; GEMM → combine/reduce; epochs; variable-K wgrad | EP2 staged forward: routing permutation, FC1 values, reduce extent and output. No wgrad trial. |
| `flydsl/mega/fp8` (13) | Prologue, dispatch/GEMM, quant/scale reshuffle, SwiGLU, combine and both epoch bumps | EP2 staged MXFP8 forward, cold vs reused workspace; no backward or per-tile verdict. |
| `flydsl/mega/gfx1250` (11) | Prologue, dispatch/GEMM, combine, variable-K, redispatch, SwiGLU fwd/bwd | Source only: MI355X cannot execute gfx1250. Unlike gfx950 BF16, `bf16/gemm_combine_kernel.py` pads `topk_flat` with `-1`, copies live rows and slices output. Do not propagate the BF16 finding to this branch. |
| `triton/moe/mega_moe_bias_kernel.py` (4) | 3 bias-gradient reduction kernels and 1 validity helper | Source only; no bias gradients in the forward fixtures. |
| `flydsl/mega_attn` (3) | A2A in both directions, fused Ulysses forward and backward | Upstream CP2 `--quick` (GQA, MLA, A2A copies, forward/backward and fallback): `ALL PASSED`. |
| `flydsl/fused_collective_gemm` (4 additional) | AG→GEMM, GEMM→RS, GEMM→A2A, A2A→GEMM | Upstream two-rank `--quick`: first three passed. `test_a2a_gemm.py` exceeded 150 s, then 300 s on retry, no final verdict in either log. Not a confirmed deadlock. |

## Device witnesses and controls

| Precision and T per rank | Given / requested route rows | Both ranks |
|---|---|---|
| BF16 128, fresh | 128 / 128 | permutation + FC1 pass; final max absolute error 0 |
| BF16 127, fresh | 127 / 128 | permutation + FC1 pass; first unowned row 127 |
| BF16 129, fresh | 129 / 256 | permutation + FC1 pass; first unowned row 129 |
| MXFP8 127, fresh | 127 / 127 | full forward passes |
| MXFP8 128, fresh | 128 / 128 | full forward passes |
| MXFP8 127, after 128 in same processes | 127 / 128 | first unowned row 127, stopped before dispatch |

For MXFP8 the fixture uses the same workspace getter/arguments as stage 1, then checks its device count against the actual top-1 index tensor. Each passing call runs both public stages with peer routing, H=1024, I=256, identity projections on the first 256 features. Maximum absolute errors were 0.0009765625 and 0.0078125 on ranks 0 and 1 (elementwise rtol=0.1, atol=0). The failing case changes **only prior call history** relative to the fresh 127 control.

**Why it happens:** the MXFP8 [workspace getter](https://github.com/AMD-AGI/Primus-Turbo/blob/c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0/primus_turbo/flydsl/mega/fp8/symm_buffer.py#L478-L517) compares allocation sizes but returns the old layout and count. The [reduce loop](https://github.com/AMD-AGI/Primus-Turbo/blob/c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0/primus_turbo/flydsl/mega/fp8/grouped_gemm_combine_fp8_kernel.py#L475-L512) uses this count for the current index tensor, and `_combine_launch` also sizes the output from cached `num_tokens`. A conservative fix is to invalidate on logical layout changes; reusing bytes requires rebinding all per-call extents/views, not just updating one counter. No patch validated. For BF16 see the [separate source trace](mega-moe-handoff.md).

## Reproduction and receipts

Same image, torch, native extension and FlyDSL version as the [BF16 experiment](mega-moe-handoff.md#reproduce), with Python sources from the new pin. Node 218 only, GPUs 6–7, six-card FLUX uninterrupted. Separate `torchrun` commands are fresh processes; multiple arguments in one MXFP8 command reuse the same workspace:

```sh
export FLYDSL_AUTOTUNE=0
torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_fp8_reuse 127
torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_fp8_reuse 128 127
# BF16: one launch per T, 127 / 128 / 129 (see linked fixture).
# From the pinned Primus-Turbo checkout, repeat for each suite:
# mega_attn_a2a, ag_gemm, gemm_rs, gemm_a2a, a2a_gemm
torchrun --standalone --nproc-per-node=2 tests/pytorch/ops/test_mega_attn_a2a.py --quick
```

Raw logs and individual exit codes: `/shared_nfs/zirui/tmp/rkv-megascan-DmBC21Yy/`. `RECEIPTS.sha256` digest: `7d020072330af6f78da174251ce001afe757b76d8fcdfda18e17389561195a91`. A registered link failure requires the rank JSON witness, not just a nonzero exit. These trials do not establish race/deadlock freedom, coverage of EP8, or coverage of every specialization.
