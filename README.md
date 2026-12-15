# ROCm kernel verifier

This package checks two empirical claims about a kernel: **A**, whether its outputs match a trusted reference, and **B**, whether it responds to a controlled change as predicted. A stable kernel can be consistently wrong; a numerical pass need not imply bitwise stability. The core uses PyTorch and runs on CPU without ROCm or Primus. Formal verification (C) is a separate project: [rocm-lean-verify](https://github.com/zirui/rocm-lean-verify/tree/main).

## A — compare to a reference

```python
import torch
from rocm_kernel_verifier.correctness import verify_reference

r = verify_reference(lambda x: x + x, lambda x: 2 * x,
                     lambda: (torch.arange(1., 5.),), atol=0, rtol=0)
assert r.passed
```

The input factory must recreate independent, identical inputs for the reference and candidate. Set `expected_device="cuda:0"` in a live check to reject a numerically correct result returned on the wrong device. `compare_outputs` accepts already captured tensors and does not require matching devices by default. Both check count, shape, dtype and numerical values. The default requires every element to satisfy `abs(error) <= atol + rtol * abs(reference)`. For power SNR use `correctness_metric="snr", min_snr_db=40`; the threshold applies to the **worst** output. A nonfinite candidate fails; an invalid reference or a callback exception is not a numerical verdict. The [dedicated BF16 copy oracle](examples/copy_oracle.py) checks input preservation and exact output bits, including signed zero and NaN payloads.

## B — check an edit or a replay

```python
from rocm_kernel_verifier.probe import generate_probe
from rocm_kernel_verifier.pair import verify_pair

x = torch.arange(8, dtype=torch.float32)
pair, edit = generate_probe(lambda x: 2 * x, (x,), vary=[0], bounds={"y": 0}, seed=1)
assert edit["status"] == "generated"
assert verify_pair(pair, lambda x: x + x)["status"] == "pass"
```

Generation uses a deterministic CPU reference, not the candidate, to predict the response to a swap or single `replacement`. `verify_pair` checks the base, delta (including unchanged lanes) and probe; pass `device="cuda"` to run the candidate on ROCm. An unobservable edit or unsupported input abstains. `compare_measured_pair` checks previously captured base/probe outputs against exact expectations; snapshot before output buffers are reused.

`verify_replay(quiet, probe, repeats=N)` snapshots the first quiet result, rechecks quiet stability, then compares defined contiguous output bytes on up to N probe calls. A quiet mismatch abstains; a probe mismatch reports a witness. The caller owns scheduling and must order writes, snapshots and buffer reuse. Neither a callback exception nor a missing device is evidence of corruption.

### Using a check as a gate

Use `verify_reference(...).passed` for a reference verdict. For `verify_pair`, accept only `status == "pass"`; `fail` carries the check and witness, `abstain` means the test could not decide, and `error` is not a numerical verdict. Save the report before interpreting it. The historical reproduction CLIs below have their own exit convention: finding a registered defect is a successful reproduction, not a passing candidate. Performance measurement and ranking belong to the caller.

## Optional white-box check: task handoffs

When kernel source and launch arguments are available, check a producer/consumer boundary before launching the consumer. `check_handoff(producer, consumer, given=range(...), taken=range(...))` in `rocm_kernel_verifier/handoff.py` checks contiguous intervals of the **same buffer in the same units** and reports the first unowned index. Derive `given` from the actual producer and `taken` independently from the consumer's indexing and runtime arguments; check payload values separately with `compare_outputs`. This adapts MegaVerify's task decomposition, not its synchronization checker: passing one handoff proves neither absence of races nor deadlock freedom. For a one-to-one row transfer, `check_permutation(indices, rows)` also catches duplicate or missing rows even when every index is in bounds. Use it only where the contract requires exactly one occurrence of every row (not arbitrary top-k routes). For pooled workspaces, check the same input both cold and after a larger call. See the [Primus mega kernel inventory, device findings and reproduction commands](docs/primus-mega-scan.md).

For **compositional synchronization checking**, `check_protocol(tasks, owners, links)` verifies task-local read/write permissions, async completion, one-shot release/acquire transfers and wait cycles for a finite protocol. Its `pass` is scoped to the supplied model. See the [worked example, Primus source scan, mutation tests and GPU control](docs/compositional-protocols.md); unsupported whole kernels are explicitly `incomplete`.

## Run the checks

From this checkout with Python ≥3.10 and a suitable PyTorch build:

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests
```

Archive checks are optional; [PROVENANCE.md](PROVENANCE.md) lists their inputs. On an allocated **single visible gfx950**, with ROCm PyTorch, run the opt-in smoke from the checkout:

```sh
RKV_ROCM_SMOKE=1 python -m pytest -v -s tests/test_rocm_smoke.py
```

This runs known-good and intentionally faulty candidates on GPU, checks the generated response witness, and distinguishes unstable quiet controls from a probe byte mismatch. Opting in with the wrong runtime/device is a setup error, not a skip or a scientific result. The smoke does not exercise Primus. See [the measured controls, witnesses and coverage limits](PROVENANCE.md#device-validation) for the separate historical reproductions.

### Primus-Turbo YAKK census

The [census ledger and findings](docs/primus-yakk/README.md) track the original 922 contracts and separate fresh device observations from historical scores. [AMA-354](docs/primus-yakk/AMA-354.md) uses a different stock build and is tracked outside the census.

### Historical Primus trials

Inside an isolated single-MI355X environment with the pinned stock software already installed, run each command in **two independent cold processes**, with an empty private home/cache each time. The first three commands require Primus-Turbo `de8fa6ca` (dev4); the fourth requires `25fb2df6` (dev26).

```sh
python -m examples.primus.repro GROUPED-01 --run
python -m examples.primus.repro DENSE-CK-HYBRID-01 --run
python -m examples.primus.repro NORM-FP4-01 --run
PRIMUS_TURBO_GEMM_BACKEND=flydsl PRIMUS_TURBO_AUTO_TUNE=1 FLUX_FP4_PASSES=off \
  python -m examples.primus.ama354 --run --phase all --repeats 2048
```

Retain the full log and exit code. Only exit **1** with final JSON `historical_signature` (first three) or `controlled_overlap_mismatch` (AMA) counts as the registered positive result. Exit 0 indicates no witness; exit 2 is inconclusive. An error, timeout or missing log is not a numerical observation.
