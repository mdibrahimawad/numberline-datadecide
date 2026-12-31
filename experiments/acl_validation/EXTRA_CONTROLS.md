# Reviewer controls after the primary diagnostic

The controls are retrospective. They leave the existing acquisition, primary statistic and pass rule unchanged.

## Public model control

Run after downloading the main results. Upload acl-extra.tar.gz to /workspace and use the same two-GPU pod and existing environment.

~~~bash
cd /workspace/acl-runpod && tar --no-same-owner -xzf ../acl-extra.tar.gz && bash runpod_jobs/acl_extra.sh
~~~

The launcher checks the main results, loads cached models offline, and caps each parallel worker at 30 minutes. The pod continues billing until stopped. Download extra-results.tar.gz and verify both archives. Retain the primary results even if this control fails.

Each public model gets 18,960 rows, five new prompt sets and fresh prose probes. For each set use 54 contexts (6 per added leading digit), six target bands, two final separators, two prefix widths and two token conditions, plus 600 probe training and 600 validation rows. Within a condition add one leading digit to the same three-digit suffix. Hold both earlier examples and the target fixed. Match the final separator index and endpoint between three and four digits by restricting both prefixes to two tokens. The comparison condition goes from one to two prefix tokens and keeps the same examples, leading digit and target but uses a different suffix. The fixed design and source hashes are in control.json. To regenerate, call runpod_jobs.acl_controls.freeze with the pinned tokenizer Path and a new output directory Path.

The outcome is T from PARSING.md, the between-recipe difference in J(3). Report all five seed values, mean and conditional interval for each condition, their paired difference, the three target-length contributions and calibration. The equal-count 300M estimate is the main sensitivity, with 1B follow-up. A positive effect with a lower interval bound above zero and adequate probe transfer would weaken a pure token-count explanation. A wide interval is inconclusive. A reversal challenges robustness. The restricted suffix samples differ in frequency and identity. Target length still correlates with token count, and prefix magnitude changes. This cannot identify semantic parsing, isolated code exposure, or causal mediation. Never combine these scores with the original B test.

## Conditional trained model control

Requires the actual trained model directories including config.json and safetensors. Verify provenance and independently reproduce archived endpoints before making claims. Never substitute public base weights. In the same extracted project, run each available seed once after verifying its two weight paths and checking costs.

~~~bash
export HF_HOME="$PWD/.hf" HF_HUB_ENABLE_HF_TRANSFER=0
.venv/bin/python -m runpod_jobs.acl_controls paired 300M --root /workspace/e18b/ckpt --seed 0
~~~

Use seed 0–4 for 300M or 0–2 for 1B. Within root the paths must be code_commajoin_s0/t100 and code_commasp_s0/t100, with _1B appended to the run name for 1B. This mode is separate and has no automated billing control. Download the paired JSON and NPZ files separately. It records checkpoint hashes, uses strict loading diagnostics, and compares both training arms under joined and spaced tests with exactly the same original ten-band draws per test. All-draw PC1 uses deterministic full SVD in float32. Reuse that axis for joint successes under the original first-integer rule. Summarize means over layers then medians over prompt seeds within each arm before subtracting. Undefined joint cells remain absent. Analyze the all-draw joined test first, then spaced and the difference between the two. Report each seed separately by scale and disclose any unavailable weights. A collapse of the effect outside successful copies narrows the claim. The mode does not validate weight provenance or reproduce filtered endpoints automatically.

## Training-edit tokenizer check

Run python -m src.acl_validation.token_control /path/to/tokenizer.json with tokenizers 0.21.4. See [aggregate counts](../../results/acl_validation/reviewer/token_control.csv). On f(2,n) for n=1 through 10,000, semicolon replacement preserves digit-token IDs and positions. On f(2,-n), digit IDs still match but the signed span and absolute digit positions change in every case. On 93 repository Python files at 3863aba, 678 of 2,399 edited sites change digit positions, including upstream shifts. The five archived training snippets contain no relevant edits, so none can verify the complete training streams. The code sample is a stress test, not a StarCoder prevalence estimate. Do not claim identical token sequences.
