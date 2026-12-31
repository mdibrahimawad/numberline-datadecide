# Planned contrasts: where the plans are, how far their timing can be checked, and deviations

The paper calls a contrast *planned* when its arms, measure and decision rule were written down before the run.
The plans are the `PREREG*.md` files below. Each addendum states the time it was written.

## How far the timing can be checked

- **E20** (`E20_review/PREREG_E20.md`): pushed in commit `67af0bb` (2026-12-30 14:35 UTC), before any end-of-training
  result existed. What had already been seen at that time is listed in the file.
- **E16–E19** (`E16_number_cooccurrence/`, `E17_efficient_coding_robust_beta/`, `E18_code_causes/`): these plans were
  written during the work but first committed to this repository together with their results (`641aa6e`, 2026-12-28),
  and the E19f addendum together with the E19f results (`e6215c9`). The git history therefore does not by itself show
  that they came first. The paper uses "planned" rather than "pre-registered" for this reason.
- **E13, E14** (earlier history of this repository): the plan commits precede the data commits (e.g. `14c3973`, frozen
  before the real-data run of E14).

## Deviations and additions

| What | Planned | What happened |
|---|---|---|
| Comma contrast, 300M | 2 seeds (E19), then seed 2 (Addendum 1), then seeds 3–4 (Addendum 2) | seeds were added in three steps, each with its own rule; all three rules were met |
| 1B replication | 1 seed, confirmatory (Addendum 3) | extended to 3 seeds (E19e); the paper reports all 3 |
| Semicolon arm (E19f) | added after a review comment on number tokens | 5 seeds; rule met for the comma account |
| Dose arms (share p of commas joined) | rule: Spearman ρ > 0 and E(0.75) > E(0.25) | passed with 2 seeds, but the curve is not monotonic; reported as a threshold, not a dose–response law |
| Public-model comparison (23 models), Pythia checkpoints, activation patching, separator sweep | not planned | reported as exploratory |
| Fixed-direction readout | added after PC1 fits became unstable above 7B | used for the public models and as a check on the training arms |
| E21-B public-model intervals | 23 models | 20 ran. Qwen2.5-14B, Qwen2.5-72B and Llama-3.1-70B failed because the pod disk filled with cached weights. The rule was applied to the 20 models that ran |
