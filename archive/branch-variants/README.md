# Branch consolidation record

The ACL branch integrates all six remote tips below. The merge kept the later comma-study analysis at the normal paths. New paths were restored from the other studies. Differing earlier versions are stored here for provenance. [Inventory](inventory.csv) records their original path, preserved path, commit and exact Git blob. These snapshots are partial. Use the recorded commit to reproduce an earlier tree.

| Source | Tip at comparison | Treatment |
|---|---|---|
| main | 048e4c9 | Already in history. Six older file variants preserved. |
| numberline-comma-results | 3863aba | E16–E21 and the paper draft form the working baseline. |
| acl-2027-final | a34f8a6 | CPU reanalysis and GPU protocols. Pre-consolidation documentation preserved. |
| claude/busy-gates-cwesv2 | 42b69ee | 83 differing files preserved in E18, including earlier seed-zero outputs. Never pool these as additional seeds. |
| claude/dazzling-fermat-1l665q | e42cf95 | 19 added files for the memorization pipeline and 10 variants. No completed GPU study claimed. |
| claude/relaxed-keller-a4rdiz | ff18a90 | 256 added files for the exclusion audit, probed numbers, E15 and truth topology, plus 11 variants. |

The six tips are ancestors of this branch. Original path coverage and blob preservation are checked by running `python -m src.acl_validation.branch_check` in a full clone. This covers files tracked at those tips. Weights that were never committed and data held on external services cannot be recovered by merging.
