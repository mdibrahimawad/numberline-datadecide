# E18 P1 (exploratory): does compression lose information about the number?

Idea: [`IDEAS.md`](IDEAS.md) P2-group, probing literature. Code: `src/e18_p1_probe.py`. Data: the saved
top-5 PCA scores of A1 and Stage C (`results/e18/p1_probe.json`). Not pre-registered (exploratory, free).

**Method.** For every model and prompt format: 5-fold cross-validated linear read-out R² of log10 n from
(a) all 5 saved PCs and (b) PC1 alone. Inside-length bands; mean over layers 5–11 (scaled by depth); median
over 3 prompt seeds.

| Format | Code minus no-code, read-out from 5 PCs (pairs > 0) | Code minus no-code, read-out from PC1 only (pairs > 0) |
|---|---|---|
| standard `n=`, no copy filter | ≈ 0 (8/15) | **+0.02 to +0.16 (15/15)** |
| standard `n=`, copy filter (A1) | ≈ 0 (7/15) | +0.07 median (13/15) |
| plain English | ≈ 0 (6/15) | ≈ 0 (4/15) |
| arrow list | ≈ 0 (3/15) | ≈ 0 (6/15) |

300M–1B medians, standard format: R²(log n, 5 PCs) = 0.944 for both. R²(log n, PC1) = 0.92 with code vs
0.87 without code. In plain English: 0.95 / 0.95 and 0.92 / 0.93.

**Reading.** In the `=` format the no-code model still carries the number's size just as well (5-PC read-out
equal), but less of it lies on the main axis: its number line is bent or spread over several directions.
The low β is a change of geometry, not a loss of information. With code, or in plain English, the main axis
carries the number as well in both models.
