# Number-line experiments and audit • January 2027

**Results update.** The [full evaluation and replay](../results/acl_validation/next/) and [H1 study](../results/acl_validation/sources/) are complete. The planning notes below describe the earlier audit checkpoint.

Research checkpoint based on `ca1b916` on `acl-2027-final`. This is an interim audit. No manuscript files, historical outputs or HPC configuration were changed. No H1 output was supplied or inferred. No paid jobs ran.

## Decision map

| Problem | Evidence and decision | What remains |
|---|---|---|
| 1. Sources | [Exposure and alignment](history/README.md) found that a fixed token dose does not guarantee identical exposure. Synthetic comma edits preserve alignment on 1,000 positive test cases and break it in all 1,000 negative-number cases. | Await the original four-arm H1 experiment. Numeric versus identifier training needs matched real streams and a budget. |
| 3. Geometry and behavior | [Warp and swap](warp.md) test curvature at fixed endpoints and a rank-one donor comparison. Judge calibration, actual unfiltered β and P3, paired odds, shams and task preservation separately. | GPU engineering pilot, then gated evaluation. An artificial edit cannot prove natural mediation. |
| 4. Mechanism | [Counting intervention](mechanism.md) uses two directions, active shams and conditional component tests. The older patch used an earlier-token sham that causal masking leaves unchanged. | Check behavioral effects. Block 2 attention restoration is a structural control. No unique mechanism follows from successful restoration. |
| 5. Training uncertainty | [Paired refits](history/intervals.csv) reproduce the 1B joined minus spaced estimate +.26797. The exact first-success intersection at fixed saved PC axes gives +.26948 [−.02477, .56372]. Both intervals include zero. | No extra training seeds. At 300M the preserved records cannot identify all initial successes. One guaranteed subset reverses and one seed lacks support. |
| 6. Transfer | [Ordering](ordering.md) uses competent max/min strata on unseen 3- and 4-digit pairs. Preserve both orders, full-answer mass, individual outcomes, ties and failed controls. | Bounded comparison across four related checkpoints. No evidence for universal transfer. |

The three independent reviews covered geometry, mechanism and statistical reconstruction. Cross-review changed the pilot partitions, separated adjacent suffix clusters and identified a structurally redundant restoration check. These were internal technical reviews. No external review outcome is implied.

## Corrections and severity

1. **E18 B2 reproducibility defect, corrected.** The full-suite regression reproduced a mismatch at tests/test_e18_b2_analysis.py line 26. The consolidated results/e18/b_report.json differs from the report used for b2_final.json on four seed-zero arms. src/e18_b2_analysis.py now authenticates the original report, reads the four corresponding archived sidecars and carries control trajectories to the plot. The original report blob a813295f matches commit 19e9ea7. The later report is still available by explicit argument. [Both analyses](audit/variants.json) give +.10545 versus +.12353 for the mean code effect and .23636 versus .24848 for the OLS rank correlation. All ten verdicts agree. Do not pool these runs as new seeds. No rerun of training is indicated by this error.
2. **Interpretation of transfer scores, corrected prospectively.** Historical src/e19_mech.py line 135 stored Pearson correlation squared. A shifted predictor can have perfect association and negative predictive R². Future outputs retain the old field for compatibility and add unambiguous correlation and calibration fields. Stored correlations alone cannot recover predictive R². Independently replayed layer-11 calibration invalidates the 1B magnitude interpretation of the older patch. Its state displacement is still measurable.
3. **Behavior scoring caveat.** [E19 prefix examples](reconstructed.json) give a concrete automatic advantage to the shorter answer. The impact is bounded for the audited tokenizer. The historical 600 rows are neither balanced across orders nor unique. The correction for new evaluation is described in ordering.md. Old aggregate files lack item predictions.
4. **Optimizer instability localized.** Of 3,723 historical layer fits, one absolute log-β discrepancy exceeds .001. StarCoderBase-7B, seed 45, layer 28 moves between opposite bounds, about 403.426 versus .00248. The current solver checks competing basins and endpoints. The seed mean changes from 25.412 to 1.681. The model median stays 1.654 and that model was already excluded from the retained AAAI subset. No headline change follows.
5. **Chronology correction.** The older plans-and-deviations summary predates consolidation. On the restored branch, E16 plan b11099a precedes association result cf64cfa, but counts 989420e precede the freeze. E17 plan b58a9bc precedes d7f6eef. E18 B/C plan 8c78e2a precedes pilot result ca7d86e. The E16 text changed only its CPU-environment description between 42b69ee and ca1b916. This improves chronology evidence for those specific plans. It does not date private analysis or independently certify E19. E20 plan 67af0bb and subsequent additions should remain separately labeled.

## Historical review scope

The original nine-page AAAI paper and nine-page supplement evaluated 22 models. They used three identity demonstrations, four sampled bands, filtered correct outputs, a frozen layer chosen by joint monotonicity and variance on seeds 42–44, and evaluation on 45–47. The independent aggregation recheck applies the numeric, control, fit and stage screens to the saved diagnostics. Ten models contribute to six corpus means. [All 720 permutations](reconstructed.json) give r=.81399, p=.06111 and r=.81047, p=.07083. Removing Dolma gives .19395 and .09465. The six-corpus joined ACL estimate .06748 also changes the protocol. That difference cannot isolate punctuation.

The 29-page earlier ACL draft and five-page evidence record differ materially. In particular the older source, parsing, equivalence and generalization statements exceed the current support. The evidence record and tested outputs take priority for this audit. Manuscript reconciliation is deferred.

| Historical line | Review status and inference boundary |
|---|---|
| E00, E01 | AAAI retained model screen and exact inference recomputed from summary inputs. Original generation, layer selection and all corpus passes were not rerun. E01 changes the panel to 25 DataDecide recipes. |
| E02–E04 | Sampling validation, shuffled file chunks and reconstructed 100B streams feed α. Arithmetic on saved counts cannot prove actual optimizer exposure. The word-boundary regex splits comma groups. |
| E05–E09 | Recomputed recipe associations. OLS, MLE, selected-layer and fixed-layer analyses answer different questions. E07 rarity failed the E09 external check. E08 is a plan. |
| E10 and E11 variants | Exclusion and probed-number estimates are exploratory. Frequency topology, memorization forecasting, topology checkpoints and truth topology have different targets. No completed memorization GPU result inferred. |
| E12–E15 | Manifold tests have power limitations. E13 is discovery-only with incomplete Qwen cells. E14 length jumps and E15 mixed token-count effects do not identify a single mechanism. Uncommitted vectors limit independent validation. |
| E16–E17 | Co-occurrence and efficient coding do not establish an independent mechanism after source adjustment. Reviewed plan lineage. Full event extraction and training streams not reprocessed. |
| E18–E20 | Independent 72-row archive refit, 314 digests, support bounds, version replay and exposure screen. Same joined test, paired continuation seeds. The 300M outer-band effect reverses. Near-zero residual does not imply equivalence. |
| E21 | A remains inconclusive. B fails its written direction. The separate joint coverage is 17/23, with 19/23 for each marginal. Reused models, probe seeds and families are dependent. |
| Later GPU archives | Boundary and equal-token effects survive replay. Width and value contrasts differ. Cue controls failed. Counting is conditional and the suffix dominates. Ten tasks and B1/B2 do not establish semantics. Replayed five-study, ten-task and A1–A6 checks. |

## Verification and limits

The six fetched tips matched the inventory. Branch preservation checks passed. The structural ledger covers 24,000 branch paths and 34,618 non-deletion change entries including merge-parent comparisons across 312 commits. All 8,877 distinct blobs matched Git hashes. The scan parsed 503 Python ASTs and 2,723 JSON or notebook objects, and checked shapes, dtypes and nonfinite counts across 1,574 NumPy blobs without pickle. A nonfinite count needs study-specific interpretation. Hash checks, parsing and contact sheets do not establish scientific validity. Exhaustive semantic reading of every historical variant, independent checking of every figure, reconstruction of every raw-to-plot transformation and the final post-H1 audit remain incomplete. The ledger records structural operations only. Use audit/scan.py on the original full clone for the same scope.

Rebuilt geometry, evidence and training tables in a separate copy and compared 14,536 rows across 39 CSVs. [Comparison log](audit/table_check.txt) lists directory, file, rows, discrepancies and example. All passed at relative tolerance 1e−5 and absolute tolerance 1e−7. The initial partial scratch checkout and dependency failures were corrected before comparison. Offline replay checks archived scores. It cannot reconstruct missing activation vectors or weights.

Run from repository root with the dependencies in next/requirements.txt, pytest and Python 3.12.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MECH_TOKENIZER="$PWD/next/tokenizer.json.gz"
python -m pytest -q next tests/test_e18_b2_analysis.py tests/test_e19_transfer.py
python -m next.reconstruct
python -m next.audit.variants
python next/history/recheck.py
python next/history/layout_screen.py
python next/package.py /tmp/release
```

The standalone worker passed 13 CPU tests, and the offline history module passed four. See [RunPod instructions](RUNPOD.md). The archived tokenizer comes from the earlier ten-task bundle. Its uncompressed SHA-256 matches all four pinned tokenizer files. Expected weight hashes are from the pinned model file metadata. A tiny random 16-block model exercised the three study paths. The real reduced 300M CPU checkpoint ran the ordering pilot, then the longer local intervention pilot was stopped for cost in CPU time. A focused smoke verified the actual 5th-block edit and undo, plus residual, attention and MLP swaps on one item. The first standalone smoke helper lacked inference mode. The corrected helper passed. See smoke/ for engineering outputs only. No effect decision uses these samples. Neither CUDA operation nor total 4090 runtime has been measured. Do not start full evaluation before the separate GPU pilot and budget check.

### Additional sampling correction

The Python 3.12 decoder could request 128 KiB before producing a line, consuming the entire 130,832-byte E02 gzip fixture in one read. The two requested 16 KiB units were empty even though total counts over all units matched. The reader in modal_app/sampling_validation_app.py now limits each compressed read to one quarter of a unit and uses a separate cache key. The regression now requires both requested units to be nonempty. This bounds read-ahead but does not make compressed offsets exact document boundaries. The default 1 MiB unit already exceeds four such reads. The completed SlimPajama study used Parquet. The planned LLM-JP gzip validation has no completed result in the reviewed catalog. No historical α change is attributed to this fix.

### Additional layer-selection correction

The separate 60M DataDecide smoke unexpectedly selected hidden state zero, with explained variance 1 and joint score .810. The final equals token at that point is an uncontextualized embedding. Centering repeated constant rows can create misleading PCA scores. src/datadecide_sweep.py now restricts joint selection to contextual layers and labels the changed criterion. None of the 25 archived E01 selections used layer zero. The ACL estimates already use a fixed middle window. This change affects future selection and does not replace historical scores.

### Test record

A first full run in the scratch checkout had 117 passes, 5 failures, 2 skipped modules and 8 errors. Missing dependencies and a read-only model cache accounted for most problems. With a writable local HF_HOME and the historical dependencies installed, 36 tests passed in the targeted retry, with two gzip failures on the old reader. Both then passed against the corrected reader. Twelve memorization topology tests passed independently. The E18 regression and new version and transfer checks passed. These are overlapping targeted runs, not a single clean full-suite run. All historical headline values remain archived. The work does not certify every other study or support running new training before review.
