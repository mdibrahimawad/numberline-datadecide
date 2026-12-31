# Prefix boundary diagnostic

This is an exploratory diagnostic of four public checkpoints. It cannot demonstrate mediation in continued training. Previous results motivated this design. No training, generation, copy filtering, PC1 selection or β fitting occurs.

## Frozen design

The manifest pins DataDecide Dolma 1.7 with and without the dedicated code source, step45787-seed-default at 300M and step69369-seed-default at 1B. The four tokenizer.json files had identical SHA-256 hashes. All four revisions list safetensors weights. The local preflight checked all 30,000 inputs per checkpoint, with no discarded cells.

Each PCG64 seed 8101–8105 has 50 context rows with six interior bands. Each row shares nested prefixes of lengths 2–5, adding balanced leading digits. Only the final separator changes within a comma/semicolon pair in `a=a,b=b,p=p,n=`. The ordinary panel fixes a and b. The matched panel changes one of them (25 rows each) to compensate for the token count of p. Full-string decoding, identical paired nonseparator IDs and matched target and endpoint positions are required. A failure stops the design.

**Important limitation.** Even after position matching, 89.2% of three-digit prefixes and 1.6% of four-digit prefixes occupy one token. This discontinuity competes directly with a grouping explanation. Compensation changes demonstration content. A positive result can indicate boundary sensitivity consistent with grouping, never proof of semantic parsing.

For each seed and layer 5–11, train a standardized log10 n ridge probe on 600 prose rows (seed +100), validate on 600 more (+200), and reuse on both panels. RidgeCV uses 12 log-spaced penalties from 0.1 through 10,000. Repeated numbers are allowed. Check calibration slope, squared correlation, predictive R², bias, RMSE, per-band validation and per-length transfer. Failure to transfer, unstable axes or divergent calibration weaken interpretation.

Average predictions over layers, subtract log10 n and average within each band and then equally within target length. For each prefix width k, D(k) is the comma-minus-semicolon difference in three-digit residual minus half the sum of the two- and four-digit residuals. True log values cancel. J(k) = D(k) − D(k+1). B = J(3) − (J(2)+J(4))/2. Primary is matched B(no dedicated code) − B(code) at 300M. Identical follow-up at 1B. Require positive primary difference with lower two-sided 95% t bound above zero, positive B without dedicated code and a three-digit-driven change at k=3. Inspect both flanks and leave-one-out signs. Apply the same criteria at 1B for a two-size statement. Report ordinary B and original T (between-model J(3) difference) as sensitivities. Five independent prompt/probe sets support only conditional intervals. Preserve all contrary results.

The independent preflight found that all 500 two-digit and all 500 three-digit target slots are single tokens, while 454 of 500 four-digit targets split. Roughly 65–68% of validation target occurrences repeat a training numeral. Validation tests new contexts. Before inference we define a three-digit-driven change by decomposing T into signed contributions of target lengths 2, 3 and 4 using weights −.5, 1 and −.5. The mean middle contribution must exceed the sum of the absolute means of the other two. Report all components, including failures. This checks which target lengths produce the central jump. It does not identify semantics.

## Execution on RunPod

Use the [RunPod guide](RUNPOD.md) for the current run. Both launchers call the same worker. The input SHA remains unchanged after the independent audit.

## Alternative Modal execution

Local freeze uses NumPy, Modal SDK 1.7.1 and tokenizers 0.21.4. Add `--tokenizer PATH` for a local tokenizer.json. Compare the resulting uncompressed input hash with parsing_manifest.json before proceeding.

~~~sh
python -m modal_app.acl_parsing /tmp/prefix-frozen
python -m pytest -q tests/test_acl_parsing.py
~~~

Only after approval, supply the current conservative all-in USD per worker-hour (L4, CPU and RAM) and total approved USD budget up to 30. The reservation covers both sizes, 600 seconds per pilot and 1800 per full worker plus 120 seconds overhead each. This is a forecast gate, not provider billing enforcement. Set provider limits separately. Do not run concurrently. A failed attempt leaves a .started marker and requires manual reconciliation before retry.

~~~sh
python -m modal run modal_app/acl_parsing.py --stage pilot --folder /tmp/prefix-frozen --hourly "$RATE" --budget "$BUDGET"
# Review timings and allocation before authorizing the full stage.
python -m modal run modal_app/acl_parsing.py --stage full --folder /tmp/prefix-frozen --hourly "$RATE" --budget "$BUDGET"
~~~

Both pilots must complete and pass the 1.5× runtime margin before acquisition. Each pilot processes 1,024 rows per model and discards activations. One L4 per size runs both models sequentially in float32. Repeating the same command skips completed sizes after checksum checks. Score archives store seven layers × 5,400 predictions per arm and seed, validation followed by test rows in input order. Keep results sealed until both sizes complete. If resources or eligibility fail, defer the diagnostic.
