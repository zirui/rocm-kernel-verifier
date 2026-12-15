# Composing task protocols

`check_protocol(tasks, owners, links)` checks a **finite, concrete protocol**, not a compiled GPU binary. Split the work into serial participants (e.g. lanes); name nonoverlapping memory regions, their initial owners, and the actual synchronization that transfers access. Order within a participant matters; order of participants in the dictionary does not. No ROCm or simulator dependency in the checker.

```python
from rocm_kernel_verifier.protocol import check_protocol

owners = {'tile': ['producer']}                 # one permission share
links = {'ready': ('tile', 0), 'done': ('tile', 0)}
tasks = {
    'producer': [('async_write', 'tile'), ('drain', 'tile'), ('give', 'ready'),
                 ('take', 'done'), ('write', 'tile')],
    'consumer': [('take', 'ready'), ('read', 'tile'), ('give', 'done')],
}
assert check_protocol(tasks, owners, links)['status'] == 'pass'
```

Publish before the drain, or reuse the tile before `take(done)`, and the checker returns the task, step and violated permission. For fan-out, create one share per reader (all initially held by the producer). Any one share allows reading; **all** are required to write. A region models one conflict domain: overlapping addresses must not be entered as independent regions. `read`/`write` mean completed accesses; outstanding operations use `async_read`/`async_write` until a corresponding drain. The model conservatively forbids handing off *any* share of a busy region.

Where the producer must deliver **new data**, use `('give_fresh', link)` instead of `give` on its first outgoing share. It also requires that this task wrote the named region since its last release of any share, with no outstanding access. Initial ownership, a drain alone, and a previous generation's write are not evidence. A receiver merely forwarding permission uses ordinary `give`. Choose regions at the granularity of the write being modeled: one recorded write is not proof of every byte of a larger tensor.

**Why results compose.** Locally, a participant may only access memory it holds, may not transfer a share it no longer holds, and must drain outstanding conflicts. Globally, a link carries one fixed share, with exactly one give and one take. The checker adds program-order edges between successive link events and a give-before-take edge for each mailbox, then checks for cycles. In any topological execution a release removes a share before its acquire installs it: by induction there is no duplication and hence no unordered read/write or write/write conflict on a modeled region. A cycle or unmatched wait precludes completion. An acyclic, fully matched graph with fixed finite programs has no such wait deadlock **assuming eventual execution**. Work is linear in explicit events, shares and links (expected hash-table cost); it does not compare every pair of accesses or enumerate schedules. This is not a measured speedup over MegaVerify.

**Trust boundary.** One-shot reliable release/acquire, initially empty mailboxes, correct scope, independent physical storage, eventual progress and complete traces of the effects claimed are premises. Calling an epoch number a fresh mailbox does not establish those premises. The adapter must justify flag initialization, identity, address mapping, scope and generation. Arithmetic needs an independent reference. The checker does not model arbitrary HIP/LLVM/ISA, CTA residency, speculative reads, scheduling atomics or cache coherence. An unsupported primitive is `incomplete`; a failed model obligation is not automatically a silicon defect.

## Primus scan and controls

The [pinned scan](primus-protocol-scan.jsonl) reads Git objects at `c64aea793f2cfcaed1bd2d43b4bc3c5afc757be0` rather than importing a mutable checkout. Only use trusted sources: the adapters interpret selected pinned FlyDSL Python bodies as Python with modeled primitive bindings. A kernel and a helper in its file have **separate verdicts**. The scan enumerates both architectures and the adjacent collective GEMMs, includes both directions of the A2A factory, and excludes the inline Triton helper. Of 41 launch symbols (30 gfx950, 11 gfx1250), 4 have passing complete **body models for the stated input**, 37 have no complete kernel model. The earlier [device dispatch ledger](primus-gfx950-launches.tsv) is distinct evidence.

| Checked unit | Concrete claim | What is not covered |
|---|---|---|
| Four gfx950 BF16/MXFP8 dispatch/combine epoch bumps | All 512 lanes execute the pinned body with separate i64 arrays, two ordered one-block launches, zero initial state. Check every access against lane-0 ownership and each result against bank flip + expected increment. | Other grid sizes, overlapping launches, aliases, overflow and downstream consumers. |
| `common.claim_unit` in 7 source files (8 symbols) | Workgroup LDS broadcast and reuse, two consecutive calls, eight wave participants. Per-wave read shares go out on the publish barrier and must return before the next store. `waitcnt(0)` drains the issuing wave's LDS operations. | Caller convergence, counter allocator correctness, actual wave count at every call site. This is **one** reusable helper check, not eight whole-kernel passes. |
| `ulysses_a2a_heads_to_seq_kernel`: push → gather | Actual `_push_unit` / `_gather_unit` bodies and coordinate callbacks, EP2, first epoch, M=128, seq_chunk=128, one width-8 BF16 tensor. Check every 16-byte vector of destination rank 0's receive tile. 2 push blocks + 1 gather block = 1,536 lane tasks, 256 vectors, 765 permission transfers. Workers drain before joining the publisher; fresh system release flags, polls, reader join and system acquire authorize the reads. Also check the vector map independently. | `copy_rows`, polling, barriers and fences have modeled semantics, not ISA proofs. This covers the tile, **not** the dynamic claim scheduler, next epoch, unrelated buffers, destination 1 or the entire launch. |

The [historical calibration and GPT training-step experiment](primus-calibration.md) add the shared NT B-tile refill to four GEMM entries, and a three-call BF16 combine→reduce subprotocol to one. These are additional **partial** checks; none changes a whole-kernel verdict.

**Fault discrimination:** on in-memory copies of real source, removing either LDS barrier or either waitcnt fails the two-round claim model. Moving the A2A publisher before the join, dropping the producer join/drain or skipping half the barrier participants fails the tile model. A relaxed flag, wrong epoch or missing system acquire yields `incomplete` (not a false pass and not reported as a confirmed deadlock). Changing the BF16 epoch increment fails the value reference. These are planted controls, not new Primus findings.

**GPU control:** same public heads→seq operation, M=128, EP2, width 8, fresh workspace on Crusoe 218 GPUs 6–7. Both ranks observed `ulysses_a2a_heads_to_seq_kernel.kd`; every output equaled its reference slice (`failures=[]`, exit 0). Unmodified kernel only; FLUX on GPUs 0–5 was untouched. Raw receipt `/shared_nfs/zirui/tmp/rkv-protocol-mce4kSSe/tile.log`, SHA-256 `39898ba82b487f6bddd272c6b486b4ae9baea2485496aa0f879454ab3b802a50`. One device execution corroborates the value map; it is not evidence for every schedule.

```sh
python -m examples.primus.mega_protocol /path/to/Primus-Turbo > scan.jsonl
RKV_PRIMUS_SOURCE=/path/to/Primus-Turbo python -m pytest -q tests/test_protocol.py
# In the pinned two-GPU environment (Primus test helpers on PYTHONPATH):
torchrun --standalone --nproc-per-node=2 -m examples.primus.mega_collectives protocol_tile
```

The scanner finishes the inventory before exiting: 1 for a failed modeled obligation, 2 for incomplete coverage without a known failure (the expected result on this pin), 0 only when every reported model passes. A whole-kernel gate must require a passing verdict at the desired scope, never promote a helper verdict.
