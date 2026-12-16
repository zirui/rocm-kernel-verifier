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

Accept only an explicit pass on **every required check**, and retain the original reports. RKV keeps each entry point's existing verdict names:

| Entry point | Pass | Non-pass |
|---|---|---|
| `verify_reference`, `compare_outputs` | `.passed` (`status == "passed"`) | `incorrect_*` is a mismatch; invalid options, unsupported data, and callback exceptions can raise. |
| `generate_probe` | `generated` means a test was prepared, **not** that the candidate passed | `abstain` means no usable probe was generated. |
| `verify_pair` | `pass` | `fail` is a mismatch, `abstain` is no verdict, `error` is an execution failure. |
| `compare_measured_pair`, `compare_screen_pair` | `pass` | `fail` is a mismatch; `abstain` is no verdict. The exact comparator can raise on invalid inputs. The census comparator retains `runtime_error` for a candidate output ABI mismatch. |
| `verify_replay` | `pass` | `fail` is a stressed mismatch; `abstain` includes unstable controls, unsupported outputs and callback exceptions. |
| `check_handoff`, `check_permutation`, `check_protocol` | `pass` at the declared scope | `fail` is a violated obligation; protocol `incomplete` is no verdict. Invalid declarations can raise. |

When present, `reason_code` is machine-readable: `resource_unavailable` (requested CUDA not available), `unsupported_input`, `unobservable_probe`, `invalid_model` (including invalid oracle data or quiet control), `candidate_exception` (a caught execution callback exception), or `mismatch`. Codes refine the verdict; they do not replace it. Existing exceptions still propagate and some checks report their verdict without a code. Do not parse English diagnostics or treat an exception as evidence of wrong numbers. The historical CLIs below have a separate exit convention.

`dumps_report(result, indent=2)` from `rocm_kernel_verifier` returns strict JSON for reports with JSON-compatible fields. Nonfinite floats become the strings `"nan"`, `"inf"`, and `"-inf"`, including in nested witnesses; the result in memory is unchanged. A reference comparison that finds a numerical mismatch reports a representative `witness` with output index, coordinate, actual, expected and element budget. For SNR, the element budget is diagnostic; the SNR threshold still decides the verdict. Structural mismatches have no element coordinate.

**Callback verification** (one independent input per call):

```python
from pathlib import Path
import torch
from rocm_kernel_verifier import dumps_report
from rocm_kernel_verifier.correctness import verify_reference

candidate = lambda x: x + x
reference = lambda x: 2 * x
report = verify_reference(candidate, reference, lambda: (torch.arange(4.),),
                          atol=0, rtol=0, expected_device="cpu")
Path("callback-report.json").write_text(dumps_report(report, indent=2))
if not report.passed:
    raise SystemExit("candidate did not pass verification")
# All required checks passed; the caller may now benchmark.
```

**Captured outputs** (RKV does not execute either implementation):

```python
from pathlib import Path
import torch
from rocm_kernel_verifier import dumps_report
from rocm_kernel_verifier.correctness import compare_outputs

# Stand-ins for outputs already captured by an external runner.
buffers = {"candidate": torch.tensor([2., 4.]), "reference": torch.tensor([2., 4.])}
actual, expected = (buffers[k].detach().clone() for k in ("candidate", "reference"))
report = compare_outputs(actual, expected, atol=0, rtol=0)
Path("captured-report.json").write_text(dumps_report(report, indent=2))
if not report.passed:
    raise SystemExit("candidate did not pass verification")
# All required checks passed; the caller may now benchmark.
```

**Execution and tensor contracts.** Reference checks compare dtype by default and enforce candidate device only when requested. They compare values, not strides, aliasing or input preservation. The task owns the input domain, oracle, tolerances and legal edits. Callback factories must recreate independent, equivalent inputs (including the required stride and alias relationships); an in-place kernel needs fresh state and explicit mutation checks if preservation is required. Probe generation needs a repeatable CPU reference and contiguous, non-aliased CPU inputs with zero storage offsets. `verify_pair` copies its inputs, refuses shared storage or copies that change strides/offsets, and checks output dtype, device, shape and strided layout. Packed data requires decoded values or a suitable exact oracle. Use replay only when bitwise repeatability is part of the contract, and compare only defined bytes.

Order GPU writes before snapshots and comparisons, and snapshot before reusing buffers. Use a clone on the appropriate stream with the necessary synchronization; `detach()` alone does not snapshot. Callbacks run in the calling process and **are not a sandbox**. Execution isolation, timeouts, retries, benchmarking and ranking belong to the caller.

## Optional white-box check: task handoffs

When kernel source and launch arguments are available, check a producer/consumer boundary before launching the consumer. `check_handoff(producer, consumer, given=range(...), taken=range(...))` in `rocm_kernel_verifier/handoff.py` checks contiguous intervals of the **same buffer in the same units** and reports the first unowned index. Derive `given` from the actual producer and `taken` independently from the consumer's indexing and runtime arguments; check payload values separately with `compare_outputs`. This adapts MegaVerify's task decomposition, not its synchronization checker: passing one handoff proves neither absence of races nor deadlock freedom. For a one-to-one row transfer, `check_permutation(indices, rows)` also catches duplicate or missing rows even when every index is in bounds. Use it only where the contract requires exactly one occurrence of every row (not arbitrary top-k routes). For pooled workspaces, check the same input both cold and after a larger call. See the [Primus mega kernel inventory, device findings and reproduction commands](docs/primus-mega-scan.md).

For **compositional synchronization checking**, `check_protocol(tasks, owners, links)` verifies task-local read/write permissions, async completion, one-shot release/acquire transfers and wait cycles for a finite protocol. Its `pass` is scoped to the supplied model, launch assumptions and covered paths. Bind the model and its evidence to the **current candidate** (for example, record the source or build digest and launch configuration, and rederive or revalidate the model after edits). A passing old model cannot certify a new kernel, and a passing helper cannot certify a whole launch. See the [worked example, Primus source scan, mutation tests and GPU control](docs/compositional-protocols.md); unsupported whole kernels are explicitly `incomplete`.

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
