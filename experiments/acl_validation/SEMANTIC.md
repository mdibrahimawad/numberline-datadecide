# Does a cue change how a model uses a comma?

This is a new behavioral diagnostic for the four public 300M and 1B checkpoints. It tests a prediction of the interpretation account. It cannot identify the cause of a training effect, establish mediation through β, or prove how a model reads the original copying prompts.

## Run after both previous archives are saved

Use the same two-GPU pod. The bundle uses its existing Python environment and checkpoint cache offline. It does not write to either previous experiment's files.

```bash
cd /workspace
tar --no-same-owner -xzf acl-semantic.tar.gz
cd acl-semantic
nohup bash runpod_jobs/semantic.sh > /workspace/semantic.log 2>&1 < /dev/null &
```

Check with `tail -30 /workspace/semantic.log`. Each of two parallel workers has a 30-minute timeout plus a 15-second kill grace period. Startup and summarization take extra time. The script does not stop billing. Download `acl-semantic/semantic-results.tar.gz` and verify all three archives before deleting anything. If a worker fails, preserve the log. The start marker prevents accidental repeat launches.

## Design frozen before inference

Compare “One number: 3,456” with “Two numbers: 3,456” and “Raw data: 3,456”. Ask whether the last number is greater than a threshold, and reverse the question. Example thresholds 600 and 3300 both separate 456 from 3456. Thresholds 300 and 3600 give the same answer under either reading. No human labels are used.

* Each of four phrasings has 64 independently generated blocks. A block shares four explicit demonstrations and crosses two suffixes around the same three-digit pivot, two thresholds (pivot alone and pivot prefixed with the same digit), both directions, and five renderings. The first two phrasings form the main panel. The last two are a fixed replication panel. All four are reported and none are selected by score.
* The three joined renderings change only the cue. Verify identical token IDs from the query colon onward and identical positions. Also evaluate unambiguous renderings 3456 and 3; 456 as competence controls. Those controls may differ in token count and are excluded from the primary contrast.
* Measure next-token log probability of “ Yes” minus “ No”, reversing the sign for smaller-than questions. Both labels are one token. Report their combined probability mass as a diagnostic. This is a forced choice even when neither label is a likely free response.
* Freeze with `python -m src.acl_validation.semantic freeze --tokenizer PATH_TO_TOKENIZER_JSON` in a clean working copy using the pinned tokenizer and tokenizers 0.21.4. Verify the decompressed input hash against DIGEST. The launcher uses the already frozen 10,240 rows. Reproduce the summary by placing the four score arrays and inputs in a clean bundle directory and running `python -m src.acl_validation.semantic summarize`.

## Decision rules

Primary endpoint per checkpoint is the single-cue minus pair-cue difference in signed log odds on interpretation-switch cases, minus that difference on same-answer cases. An additive cue preference cancels. Report both components, both question directions, both threshold widths, panel and individual phrasing estimates. The 95% percentile intervals resample complete blocks within fixed phrasings 4,000 times. They quantify prompt variation only.

1. Require at least 60% accuracy separately on plain and delimited controls and on their corresponding joined cues in each panel. Use four-digit thresholds for single values and three-digit thresholds for lists. Also require at least 60% accuracy on same-answer trials separately for each joined cue across both widths. Within each check, both suffixes and both question directions are equally likely. A cue-only, threshold-only or fixed response cannot pass systematically. Failure makes interpretation inconclusive.
2. For a positive diagnostic require the pooled lower interval bound above zero, both direction and both width means positive in each panel, and both cue answers correct together on over half of switch trials in each panel. These are prespecified descriptive safeguards. A failed criterion weakens the reading claim. Report all results even on failure.
3. Exploratory only, report the fraction of neutral switch choices consistent with one quantity (ties count half) and paired no-code minus full-recipe effects across identical blocks. Interpret a recipe contrast only if both checkpoints pass at that size. The two sizes are separate comparisons. Intervals are unadjusted. A directional difference can reflect response bias, lexical heuristics, or the demonstrations. Neither recipe comparison separates StarCoder from StackExchange.
