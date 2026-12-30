# OpenLLaMA-7B tokenizer/BOS PCA rerun

- Model: `openlm-research/open_llama_7b`
- Corrected MLflow run: `4789b9b42c454683bdb122f9a83e1741`
- Modal app: `ap-Z3a1xJTHS1kNVpU5OCJML1`
- Unchanged probe: groups `1,2,3,4`; 30 targets/group; 3 in-context examples; 3 seeded runs; PCA layer selected by maximum explained variance.
- Correction: `LlamaTokenizer` with `use_fast=False`; prompt encoded without implicit special tokens; exactly one BOS token (ID 1) prepended.

| PCA metric | Original | Corrected | Delta |
|---|---:|---:|---:|
| Best layer | 14 | 14 | 0 |
| Explained variance | 0.555795 +/- 0.007361 | 0.555837 +/- 0.007345 | +0.000043 |
| Absolute Spearman rho | 0.852138 +/- 0.009244 | 0.851764 +/- 0.009390 | -0.000374 |
| Compression factor beta | 3.124924 +/- 0.594309 | 3.128285 +/- 0.594669 | +0.003361 |

## Tokenization audit (first seeded run)

- Slow tokenizer confirmed: `LlamaTokenizer`, `is_fast=false`.
- BOS: 120/120 prompts begin with BOS; 0/120 have duplicate leading BOS tokens.
- Extraction position: 120/120 prompts end in a token that decodes exactly to `=`; hidden states are extracted at this final token.
- Target numeral lengths in prompt context: 10 one-token, 37 two-token, 30 three-token, 27 four-token, and 16 five-token targets.
- Multi-token targets are retained because the representation is extracted from the final `=` after the complete numeral, not from one numeral subtoken.

The corrected metrics are effectively unchanged. In particular, beta changes by 0.11%, so the tokenizer/BOS correction does not alter the OpenLLaMA-7B number-line conclusion.
