# Paper evidence and figure sources

Use [evidence.pdf](evidence.pdf) for the current experiment summary. The [project guide](../../../README.md) maps the paper sections to the analyses and caveats. The manuscript in the parent folder predates this audit.

| Paper asset | PDF | Table rows | Source |
|---|---|---|---|
| Recipe associations by prompt | [Figure](recipes.pdf) | [Correlations](associations_rows.tex) | [Recipes](../../../results/acl_validation/evidence/recipes.csv) |
| Joined training versus spaced and semicolon | [Figure](training.pdf) | [Paired differences](training_rows.tex) | [Training pairs](../../../results/acl_validation/training/pairs.csv) |
| Prefix boundary and token controls | [Figure](boundary.pdf) | [Probe contrasts](boundary_rows.tex) | [RunPod](../../../results/acl_validation/runpod/) |
| Semantic comprehension checks | [Figure](semantic.pdf) | [Cue effects](semantic_rows.tex) | [Frozen scores](../../../results/acl_validation/semantic/) |

The final two pages summarize the [five follow-ups](../../../results/acl_validation/five/), [six audits](../../../results/acl_validation/audits/) and [ten tasks plus B1 and B2](../../../results/acl_validation/ten/). Use [counting rows](counting_rows.tex) and [copying rows](copying_rows.tex) with their denominators and control labels.

The plotted points and tables share the same inputs. The generator checks correlations against the recipe summaries and recomputes intervals from seed values. [values.tex](values.tex) supplies the six-corpus estimate and eligible pair counts. [evidence.tex](evidence.tex) shows the table headers, figure legends, scope and units. For a paper working from `paper/acl/` use `\includegraphics[width=\linewidth]{validated/boundary.pdf}` in a full-width figure. Use the supplied legends so colors and uncertainty units remain explicit.

From the project root with NumPy, SciPy, Matplotlib, tokenizers 0.21.4 and pdfLaTeX installed, run

```bash
python -m src.acl_validation.verify_runpod
python -m src.acl_validation.verify_semantic
OPENBLAS_NUM_THREADS=2 python -m src.acl_validation.replay_followups
python -m src.acl_validation.followup_tables
python -m src.acl_validation.paper
(cd paper/acl/validated && pdflatex -halt-on-error -output-directory=/tmp evidence.tex && cp /tmp/evidence.pdf .)
```

Inspect the PDF after regeneration. The text describes the current direction of effects and must be reviewed if new data change the estimates.
