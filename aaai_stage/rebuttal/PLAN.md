# Rebuttal experiments (AAAI-27 submission 42639)

Sources read: `reviews/review.text` (H7EL, FoZw, VRQv, a1nj, AI review), the submission and its
supplement (`paper_aaai/`), the rebuttal draft (`aaai/reviewers/*.tex`), the colleague's
DataDecide repo (github.com/mdibrahimawad/numberline-datadecide, branch `claude/relaxed-keller-a4rdiz`,
esp. `docs/rebuttal.md`, `docs/findings.md`), and the Modal volumes in all 10 workspaces.

## 1. What already exists (do not redo)

| Evidence | Where | Answers |
|---|---|---|
| 25 DataDecide 1B models (same arch/tokenizer/100B tokens), paper protocol: α–β r = 0.56 | colleague E01 | confounding (H7EL, VRQv, a1nj), "only 6 corpora" |
| 10-group β (9 gaps), seed s.d. 0.015, median R² 0.89, agrees with 3-gap β r = 0.96 | colleague E06 | a1nj Q3 (fit from few points) |
| Matched α (counts on the probed numbers): r = 0.82, ρ = 0.77, LOO 0.79–0.84, no Dolma 0.68 | colleague E11 | VRQv Q2, H7EL sensitivity |
| Exact training-stream counts (repeats counted, no sampling weights needed) | colleague E04 | VRQv Q3 |
| Blind exclusion audit | colleague E10 | VRQv Q1, H7EL |
| DCLM→Dolma mixing dose-response: α flattens and β rises (ρ = 0.90) | colleague E05 | FoZw ("changes in the frequency distribution") |
| Number line appears abruptly with the copy skill (Pythia-1.4B, OLMo-2-1B checkpoints) | colleague E11-ckpt | FoZw (partly) |
| Number codes include a last-digit/parity structure (shape search) | colleague E11 | AI review (Fourier/digit structure) |
| **Raw hidden states, all layers, 6 seeds, all 22 paper models** (numeral probe) | Modal `numberline-robust-pca` in k2-migration, aaai-ws1/2/3 | CPU re-analyses below |

Negative results to state honestly: E01 is Dolma-driven (without Dolma r = 0.22); E09 Paloma
out-of-sample: no frozen formula transferred; E11 matched α was defined after seeing DataDecide.

## 2. New results already computed (CPU, this session)

**Matched α on the paper's own corpora** (E11 definition applied unchanged, `results_aaai` counts):

| set | paper α | matched α |
|---|---|---|
| 6 retained corpora, β_NL | r = 0.81, ρ = 0.60 | r = 0.88, ρ = 0.94 |
| all 10 corpora (no exclusion) | r = 0.63, ρ = 0.18 | r = 0.78, ρ = 0.70 |
| 9 corpora without StarCoder | — | r = 0.50, ρ = 0.58 (n.s.) |

**Matched α on Paloma (out of sample for the definition, n = 5):** ranks in the predicted direction
(r = 0.70 at own layer) but the DataDecide line over-predicts β (Paloma α lies outside the DataDecide
range). Report as rank transfer only.

## 3. GPU runs (RunPod, parallel H100 pods, hard cap $200)

| Shard (pod) | Experiment | Reviewer | Models | Deadline |
|---|---|---|---|---|
| `dd_ckpt` | **R1** β during training: 25 recipes × steps 2.5k, 5k, 7.5k, 17.5k, 35k, 52.5k (+69,369 from E06); α–β correlation at every checkpoint, β(t) trajectories | FoZw Q2 | 150 × 1B | 8 h |
| `dd_seeds` | **R2** training-seed noise: 25 recipes × 2 extra training seeds (large-aux-2/3) → between- vs within-recipe variance, α–β per seed; **R5a** number comparison on the 25 | VRQv, a1nj, AI review | 50 + 25 × 1B | 8 h |
| `new` | **R3** out-of-sample corpora: FineWeb ablation suite (8 × 1.8B, same arch/tokenizer/350B tokens: FineWeb, FineWeb-Edu, C4, Dolma 1.6, RefinedWeb, SlimPajama, Pile, RPv2), paper protocol with all controls + E06; **R4** what orders the controls: letters with token count equal across groups (`let_fixedlen`) vs token-matched numerals, on the 5 ambiguous models + 3 references | H7EL, VRQv, AI review; a1nj Q4 | 8 + 8 | 10 h |
| `paper` | **R6** 10-group β (9 gaps, R², relative error) on 21 paper models, reported at the paper's frozen L*; **R5b** number comparison on the 21 + 8 FineWeb models (StarCoder-free β–behaviour test) | a1nj Q3, AI review | 21 + 29 | 12 h |
| `k2` | R6 + R5b for LLM360/K2-65B (vLLM TP=2) | — | 1 × 65B, 2 GPUs | 4 h |

Worst case if every pod runs to its deadline: ≈ $138 at $2.99/h per H100 (ledger adds 5 %).
Pods are deleted as soon as their shard finishes and results are pulled.

**Pre-registration for R3** (write down before β is measured): one-sided Spearman(matched α, β) > 0
over the FineWeb models that pass the paper's validity criteria; secondary: the frozen DataDecide line's
rank prediction. Counts: Paloma counts (C4, RefinedWeb, Pile, Dolma), our full-pass SlimPajama; FineWeb,
FineWeb-Edu, RPv2 need sample counts (CPU job, colleague's `runpod_jobs/corpus_sample.py`).
Risk: E09 found no α–β relation on Paloma; R3 may be null and must be reported either way.

## 4. CPU analyses (laptop, from the Modal hidden states; no GPU)

- **C1** variance-only vs joint layer selection, held-out seeds 45–47: ρ, σ², β stability, fit R² (AI review).
- **C2** prompt-bootstrap CIs and R² for β per model; example fit plots (a1nj Q3).
- **C3** inclusion multiverse: ρ ≥ {0.80, 0.85, 0.90} × σ² ≥ {0.25, 0.30, 0.35} × margin ≥ {0.05, 0.10, 0.15} ×
  R² > {0, 0.1, 0.2, 0.3}; distribution of corpus-level r/ρ; exact permutation p; LOO (H7EL, VRQv).
- **C4** partial correlation with log(parameters), within-family (LLM-JP, OpenLLaMA, StarCoder) (a1nj Q1).
- **C5** matched α: exact permutation p (720 perms), LOO, bootstrap for the table in §2.

## 5. Text-only answers

Novelty vs AlquBoj et al. 2025 (FoZw Q1); prompt-selection description (FoZw); causal wording → "associated
with" throughout (a1nj); notation fixes (β_expo vs β_NL, Eq. 3 ranks, Eq. 6 scalar centroid, PCA sign);
cite Levy & Geva 2025, Zhou et al. 2024, Kadlčík et al. 2025 with the E11 shape-search result.

## 6. How to run

```bash
python -m rebuttal.pod prices --match H100      # check price/stock
python -m rebuttal.jobs list
for s in dd_ckpt dd_seeds new paper k2; do bash rebuttal/launch.sh up $s; done
for s in dd_ckpt dd_seeds new paper k2; do bash rebuttal/launch.sh watch $s & done
python -m rebuttal.pod status                    # spend / money left / deadlines
```

Without an API key on the laptop (pods created by hand in the console: PyTorch 2.4 template, on-demand
H100, 250 GB volume, TCP 22 exposed), attach each pod by its SSH address; the deadline watchdog then
runs on the pod with the pod's own key:

```bash
TARGET=<ip>:<port> bash rebuttal/launch.sh attach <shard>
TARGET=<ip>:<port> bash rebuttal/launch.sh watch <shard> &
```

Implementation notes: `rebuttal/probe.py` filters on vLLM (all seeds × conditions per round in one
continuous-batching call), extracts states on HF in equal-length batches (verified identical to
single-prompt states), and analyses with `src.geometry` / the vendored E06 code. `rebuttal/comparison.py`
reproduces the appendix scoring (verified to 6e-8). vLLM-unsupported architectures fall back to HF.
