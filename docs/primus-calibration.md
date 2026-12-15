# Historical LDS calibration, bank reuse and a GPT training step on MI355X

These are three different claims: detection of a historical source-level hazard, empirical correctness at a shared buffer boundary, and the effect on a training step. None requires a change to the generic verifier. None converts a partial protocol into a whole-kernel pass.

## 1. Historical controls

`examples/primus/lds_refill.py` projects the first full-N NT mainloop iteration (`K_ITERS > 2`) onto the overlapping `b_cur0` region. It pairs barrier arrivals by ordinal, including the high waves' extra prologue barrier. A fragment read is pending until an LDS drain or dependent MMA; a bare barrier alone does not drain it. The low waves' refill needs the high waves' permission first. Same adapter and concrete branch before and after each fix:

| Upstream | Parent | Fixed | Witness on the parent (source lines) |
|---|---|---|---|
| MXFP8 [#713](https://github.com/AMD-AGI/Primus-Turbo/pull/713) | `3048e566`, fail | `7c9a450c`, pass | high read 193, high barrier 196 paired with low barrier 200, low refill 202 |
| BF16 [#724](https://github.com/AMD-AGI/Primus-Turbo/pull/724) | `badfdfae`, fail | `0cec90ff`, pass | high read 274, high barrier 277 paired with low barrier 282, low refill 286 |

The BF16 `persistent=True` parent **passes** this obligation: no one-barrier skew, so the dependent MMA has consumed the fragment before handoff. This is a directed regression control for a known address overlap, not automatic discovery from arbitrary ISA or a physical run of an unfixed binary. On main the projection is attached to both dispatch and combine NT paths for both precisions.

A dead `if False: ...MMA...` inserted before the bare barrier in #713's parent must not count as a drain. The extractor follows the supported full-N branch, credits only direct executed statements in that projection and abstains on unknown conditions. The **same** check rejects the dead-code variant of the non-MoE dense BF16 GEMM in #724's parent and accepts its fix (`tests/test_protocol.py`). This does not infer arbitrary control flow or lowered ISA.

## 2. MoE cross-rank handoff

`mega_combine_link.py` executes the pinned `push_rows` and `topk_reduce_bf16_tile` bodies for one BF16 primary route. For token 0, H=512, no grad gate, each of the 64 lanes reads one 8-BF16 vector. Lane 0 acquires the row's shares at its actual poll; peers acquire theirs at the actual barrier. Moving the wait or the barrier after the payload read fails, and an unrecognized poll is `incomplete`. This models the selected wave, not the convergence of other waves in the workgroup. Check three transfers to the same payload slot, alternating physical flag banks. Reject an already-satisfied next wait, an undrained publisher, and one that signals without calling the modeled `push_payload` in this generation. The attention heads→seq A2A projection uses the same `give_fresh` obligation for each writer's 16-byte vector; neither an unreachable copy nor an unreachable drain satisfies the contract. These are mutation controls, not new upstream defects. The model assumes the system-scope flag plus the modeled payload visibility contract and a completed preceding reader; it **abstains** on reuse without that last ordering premise. This is not a hardware memory-model proof for relaxed atomics or overlapping microbatches.

`mega_bank_reuse.py` exercised the actual public stages at EP2: top-1 routes on both ranks all went to rank 0, then 1, then 0. The other expert was empty. At T=128 both ranks passed route counts, dispatch/return epochs, chunk reset, and final numerical checks. Both source payloads matched exactly on the receiving GPU, including bank 1's second generation with new inputs. The rank rendezvous after each observation intentionally excludes overlapping launches. A fourth call at T=127 dispatches correctly but the reduce requests 128 rows; **stage 2 is withheld**, not counted as a new defect. See the [earlier MXFP8 cold/warm shape controls](primus-mega-scan.md).

## 3. Causal GPT parity (Crusoe 218)

Primus `ee96b2d65`, its Megatron-LM pin `4b4acac9`, and Turbo `c64aea79` Python/FlyDSL with the earlier scan's container native libraries. One Megatron GPT decoder layer: token embedding → causal attention → Primus MegaMoE vs Megatron MoELayer → logits → next-token cross entropy → backward → SGD. Use matched weights, per-rank seeded token IDs, no dropout. EP2: H/I=256/256, eight experts, top-2; EP8: 1024/512, 32 experts, top-4. All cases saw **128 actual expert-input tokens per rank**; the profiler required the expected BF16/MXFP8 dispatch symbol on the candidate and its absence on the reference. These are integration tests using Primus layers inside GPT, not the Primus CLI trainer, a long-run convergence study, or production-scale DSv3. MXFP8 is compared to the BF16 reference, not a bit-exact quantized oracle.

Worst relative L2 error across ranks (not averages); updates compare the actual BF16 parameter change, not the nearly identical full weight after stepping:

| EP / precision | MoE output | Logits | Loss | Router grad | Expert dW1 / dW2 | FC2 update | Head update |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 / BF16 | .00449 | .00417 | .000032 | .00405 | .00472 / .00429 | .02604 | .01895 |
| 2 / MXFP8 | .07600 | .04333 | .000210 | .07447 | .07062 / .07035 | .11915 | .07311 |
| 8 / BF16 | .00480 | .00549 | .000117 | .00564 | .00491 / .00445 | .02876 | .03869 |
| 8 / MXFP8 | .07677 | .06724 | .002073 | .09411 | .07225 / .07003 | .13047 | .13683 |

The per-component gates were 0.05 BF16 and 0.25 MXFP8. All four `torchrun` processes returned 0. Fixed T here does not exercise/falsify either known unaligned or cached-shape defect.

## Reproduction and receipts

```sh
python -m examples.primus.lds_refill /path/to/Primus-Turbo
RKV_PRIMUS_SOURCE=/path/to/Primus-Turbo python -m pytest -q tests
# From RKV with the pinned Primus, Megatron-LM, Turbo and RKV roots on PYTHONPATH:
torchrun --standalone --nproc-per-node=2 examples/primus/mega_bank_reuse.py
export PRIMUS_PATH=/path/to/Primus
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
# Repeat for each precision (bf16/mxfp8) and rank count (2/8).
torchrun --standalone --nproc-per-node=2 examples/primus/mega_gpt_step.py bf16
```

Raw controls, per-rank output/signatures and `step-*.rc`: `/shared_nfs/zirui/tmp/rkv-calibration-n5JMdyJf/`. Validated `experiments.sha256` digest: `387d661231329defbc067bca4548bbad484892f0fd3b4ec3be59540bc117b90f`. Earlier setup/fixture errors in this directory are not experimental verdicts. The 6-GPU performance-only FLUX run had `SAVE_STRATEGY=none`; its original logs were retained. After EP8 the original six-device overlay and image were relaunched in `/shared_nfs/zirui/runs/flux-422959-20261215T061734Z-11915`. This is a fresh run, not an optimizer checkpoint resume. Its console verified the unmasked physical six-device mapping and a real training update (`step=200 loss=0.8339`).
