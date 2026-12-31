# ACL (ARR) submission draft

**Draft status.** The existing main.tex and main.pdf predate the ACL reanalysis. Start with the [current figures and estimates](validated/README.md) and [five-page record](validated/evidence.pdf). The scripts below reproduce the historical draft only.

## Checklist for the next manuscript revision

| Location | Required reconciliation |
|---|---|
| Abstract, introduction and conclusion | Limit causal language to the controlled formatting intervention. Separate source attribution and semantic interpretation. |
| Background and definitions | Use the [single α and β convention](../../README.md#one-measurement-convention). Check the orientation of each contrast. |
| Experiments, first two sections | Use [current recipe estimates](validated/associations_rows.tex) and the joined cross-family sensitivity. Do not combine the earlier correlation with the new β. |
| Training and layout sections | Use [training pairs](validated/training_rows.tex), label the held-fixed test prompt, show uncertainty at both scales and the contrary outer-band sensitivity. |
| Thousands groups and localization | Use the [boundary evidence](validated/boundary_rows.tex) with calibration limitations. Report [failed semantic controls](../../results/acl_validation/semantic/) and leave source attribution open pending HPC verification. |
| Generalization, behavior and appendices | Preserve failed and inconclusive E21 tests, missing coverage, label direction and reused seeds. Check each legacy table against the [audit](../../experiments/acl_validation/README.md). |

## Follow-up evidence

Use [pages 4–5](validated/evidence.pdf) and the [complete record](../../experiments/acl_validation/FOLLOWUPS.md). Preserve the failed specificity prediction, separate patching from the layer-11 calibration check and report counting as a task-specific preference. The paper text and its compiled draft remain unchanged.

## Earlier draft build

`main.pdf` is the compiled paper. The folder is the full Overleaf project: upload it as is (pdfLaTeX, or `tectonic main.tex`).

The new figures (`figs/*.tex`, pgfplots) and `sections/tab_separators.tex`, `sections/tab_models23.tex` are generated from this branch's results:

    python3 make_tikz.py ../../results
