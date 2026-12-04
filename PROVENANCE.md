# Provenance

- Reference checking adapts [`kernel_evals/correctness.py`](https://github.com/zirui/kernel-evals/blob/fc24f9051b27afc254bb9c537e5c0e90f4347dd8/kernel_evals/correctness.py). Paired response generation and bitwise replay adapt [kernel-evals reference probes](https://github.com/zirui/kernel-evals/tree/42a68230fd848e9711a43ecd67cb614b11880271) and [bitwise replay](https://github.com/zirui/kernel-evals/tree/bc9150e46c66c61225de476760b3d6163e9a5f57). No top-level license or declared project license was found at those revisions; this repository does not relicense those portions.
- The [Primus fixtures](examples/primus) adapt grouped GEMM, dense FP8 gradient, norm FP4 sign and AMA-354 replay cases from the [evox YAKK archive](https://github.com/zirui/evox/tree/321163989ad16bcc5f23778711dd3d654c679530/archive/yakk) ([MIT notice](licenses/evox-MIT.txt)). The stock upstreams are Primus-Turbo [de8fa6ca](https://github.com/AMD-AGI/Primus-Turbo/tree/de8fa6ca7f4986334070d5ee62beee07552f8ad8) and, for AMA-354, [25fb2df6](https://github.com/AMD-AGI/Primus-Turbo/tree/25fb2df6b2ee8bd14e9a93522c54dbc60b1903ef) ([MIT notice](licenses/Primus-Turbo-MIT.txt)). No Primus install or sibling checkout is required by the core package.

- The [census scanner](examples/primus/census.py) adapts the original YAKK census worker, paired-output oracle, and dispatch admission logic. The external primary and supplemental freezes preserve the original fixtures and are described in the [census ledger](docs/primus-yakk/README.md); [the 922-key join](examples/primus/census_matrix.py) pins the original inventory and final historical overlay. Fresh results are not inherited from the overlay.

## Optional historical evidence

[The archive tests](tests/test_archived_outputs.py) read these data paths when supplied:

| Environment variable | Input | What is checked on CPU |
|---|---|---|
| `RKV_GROUPED_CAPTURE` | Paired grouped trial directory | BF16 base/probe/delta against logical and compact-slot predictions. |
| `RKV_DENSE_CAPTURE` | CK gradient trial directory with `case-*` subdirectories | BF16/FP16 gradient bytes, error and NaN counts. |
| `RKV_NORM_CAPTURE` | Sign case `decode.pt` | Decoded column response and first wrong coefficient. |
| `RKV_AMA_RECEIPT` | AMA-354 `WITNESS.json` | Three-phase verdicts on recorded reports, not the original tensors. |

With the paths set, run `python -m pytest -v tests/test_archived_outputs.py`. The seven tensor cases and one receipt case evaluate historical measurements. They neither call the historical candidate nor demonstrate a new GPU reproduction. Data and original runtimes are not distributed here. With all four inputs supplied, the source and the independently installed wheel each passed 71 CPU tests, including these eight archive cases; only the five GPU smoke cases skipped.

## Device validation

The release smoke passed **5/5** on a single gfx950 MI355X with Torch `2.16.0a0+rocm10.2.0a20261020`, HIP `7.17.26416` and FlyDSL `0.3.4.1`. The live reference checks accepted the correct GPU result and rejected both a numerical fault and a correct result returned on CPU. Exact FP64 `1e-200` passed zero-tolerance allclose with finite SNR (−3880 dB under the prescribed noise floor); `1e-200` against zero failed SNR. The generated pair reported the missing delta (expected 4, observed 0), and byte replay detected a probe mismatch (42→43) but abstained on a drifting quiet control. A separate synthetic probe in the earlier campaign also detected a forbidden delta (expected 0, observed 2). None of these smoke results is a Primus reproduction.

For the historical checks below, **two independent cold processes per family** completed with exit 1 and the required positive JSON verdict. GROUPED was rerun after the comparator changes. DENSE and NORM use the exact measured-pair checker, and AMA uses byte replay; neither calls the amended comparator. The hashes of their registered entrypoints, fixtures, controls and exercised verifier modules matched the source recorded with their original six live trials. The first three families used the pinned dev4 build; AMA used the pinned dev26 userland mounted read-only in a separate container, not an identical historical container launch.

| Family | Passing control | Registered observation in both trials |
|---|---|---|
| GROUPED-01 | Triton exact | hipBLASLt base/probe/delta errors 3,842/3,848/6, including three forbidden changes. First base `[127,2]`: expected 0, observed −1/256. Both approximate allclose checks passed (~65.92 dB). |
| DENSE-CK-HYBRID-01 | CK/E5M2 and Triton/HYBRID, both dtypes and gradients | CK/HYBRID: 1,024 dA and 2,048 dB NaNs in each phase for BF16 and FP16. First `[0,17]`: expected 0, observed NaN. |
| NORM-FP4-01 | Unfused row/column, fused row, residual, witness scale | Sixteen fused-column coefficients did not respond. First probe `[32,0]`: expected −4, observed +4. |
| AMA-354 | 2,048 quiet and 2,048 serialized probes stable per trial; zero measured serialized overlap | First concurrent `gl_row` mismatch at probe 255, byte 300941584 (8→1), and probe 656, byte 247667336 (163→0); measured intersections 2.909 and 2.812 ms. |

These release checks were family representatives, not a rerun of the original 922-key scan or all 19 registered differences (14 grouped, four dense, one norm). The later [frozen-census campaign](docs/primus-yakk/README.md#first-014-checkpoint--2026-12-04) records its own coverage and limits. AMA was separate from the census; a bounded replay is not a failure-rate estimate or proof of instruction-level cause.
