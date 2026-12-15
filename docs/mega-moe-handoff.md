# BF16 MegaMoE: route-table extent at the combine handoff

On Crusoe 218 (MI355X/gfx950), both EP2 ranks supplied the same T, top-1, hidden/intermediate 256, one expert per rank. Every token goes to the other GPU. The input varies by token and rank; both halves of FC1 and FC2 are identity matrices. The fixture calls the public staged ops. After stage 1 it checks the route permutation, dispatched count and packed FC1 values. Before stage 2 it compares the **live** route-table extent against the **live** token-count argument used by the reduce loop. All ranks must agree it is safe before launching stage 2.

| T per rank | Dispatch + FC1 (both ranks) | Route rows given / requested | Stage 2 |
|---:|---|---|---|
| 128 | pass | 128 / 128 | pass; max absolute error 0 on both ranks |
| 127 | pass | 127 / 128 | withheld; first unowned row 127 |
| 129 | pass | 129 / 256 | withheld; first unowned row 129 |

**Why:** [`symm_buffer.py`](https://github.com/AMD-AGI/Primus-Turbo/blob/57961652440be24c9b18a3df80add6abf4350cd7/primus_turbo/flydsl/mega/bf16/symm_buffer.py#L375-L377) initializes the logical count from heap capacity, [rounded up to 128](https://github.com/AMD-AGI/Primus-Turbo/blob/57961652440be24c9b18a3df80add6abf4350cd7/primus_turbo/flydsl/mega/bf16/symm_buffer.py#L430). [Combine](https://github.com/AMD-AGI/Primus-Turbo/blob/57961652440be24c9b18a3df80add6abf4350cd7/primus_turbo/flydsl/mega/bf16/grouped_gemm_combine_bf16_kernel.py#L554-L555) passes the unpadded indices with that count to the [reduce loop](https://github.com/AMD-AGI/Primus-Turbo/blob/57961652440be24c9b18a3df80add6abf4350cd7/primus_turbo/flydsl/mega/bf16/ep_intranode.py#L428-L435). The documented gfx950 BF16 shape restrictions do not require aligned T. A fix should keep the aligned capacity/peer stride but use the actual T of **this call** for reduce and its public result shape, including when reusing the same heap. No upstream patch tested.

This is an observed argument/extent mismatch plus a source-level read outside the tensor's logical extent, **not** an observed invalid ISA access, hang or corrupt output. No counterexample to synchronization was sought by enumerating schedules. Coverage is BF16 staged forward, EP2, top-1 only.

## Reproduce

Run from RKV on two visible MI355X GPUs with the pinned main above importable. Use separate processes per shape:

```sh
FLYDSL_AUTOTUNE=0 torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_moe 128
# Repeat with 127 and 129. Expect both rank JSONs to report the link failure (torchrun exits 1).
```

Measured environment: unmodified Python/FlyDSL sources from `git archive` of the pinned main, not the older shared checkout. FlyDSL 0.3.4.1, torch 2.12.0+rocm10.0.0. Native `_C`/lib from the container's Primus-Turbo 0.4.1.dev51, **not** a full native rebuild of main. Image ID `sha256:725f5efc888c852740ad08ac6c6b1f7048b9a74b16cb40d0f5b746c5e6efe0d4`; only render devices 176/184 and `/dev/kfd` exposed. The six-card FLUX run was left in place.

Full logs/exit codes: `/shared_nfs/zirui/tmp/rkv-mega-3UZtzDpo/checked-{127,128,129}.{log,rc}`. SHA-256 in token-count order: `5a02bbe791ea156f4b0467e5f8686923de4f477f01ae92f2eeeb2b9c163e0331`, `d72c2ed123373971bc2c6addff7518c24ba87d1bebdd86ba00ff54cfc05b3c70`, `d5239fededa7dd16e78e720807406ae6bcd252de91fffffad5227164019c0b7d`.
