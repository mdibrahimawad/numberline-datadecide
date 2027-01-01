# ACL follow-ups · results and reproduction

[Final RunPod results and replay](../../results/acl_validation/next/) · [H1 source results](../../results/acl_validation/sources/). These supersede earlier pending statuses.

[Five-study batch](../../results/acl_validation/five/) · [Ten tasks and B1–B2](../../results/acl_validation/ten/) · [Six audits](../../results/acl_validation/audits/) · [Five-page evidence record](../../paper/acl/validated/evidence.pdf)

## Evidence in order

| Stage | What was measured | Where to check |
|---|---|---|
| Historical AAAI and ACL analyses | Original estimates and protocol changes | [Study inventory](../README.md) and [reanalysis](README.md) |
| Initial GPU experiments | Prefix-width boundary and token controls | [Boundary and controls](../../results/acl_validation/runpod/) |
| Cue comparison | Yes/No comprehension failed at both scales | [Semantic archive](../../results/acl_validation/semantic/) |
| Five follow-ups | Prefix value, calibration, reconstruction, activation patching and transfer | [Protocol](FIVE.md) and [all estimates](../../results/acl_validation/five/report.json) |
| Final evaluation | Counting, change, doubling, units, words, Roman numerals, duration, modulo, ordering, lookup, free copying and state matching | [Protocol](TEN.md), [screens](../../results/acl_validation/ten/controls.csv) and [all estimates](../../results/acl_validation/ten/report.json) |
| A1–A6 | Training, sensitivity, prediction, calibration, generalization and behavior | [Review](../../results/acl_validation/audits/) |
| H1 | Equal-dose StarCoder versus StackExchange substitution | [Protocol](SOURCE.md). [HPC results](../../results/acl_validation/sources/) verified. The direct comparison remains inconclusive. |

Use reduced for the recipe without dedicated StarCoder and StackExchange and full for the recipe including both. The four models are fixed public checkpoints, shared across tests. These comparisons cannot isolate the effect of either source. The manuscript is an earlier draft.

## Offline verification

From the repository root in a Python 3.12 environment with numpy==1.26.4, scipy==1.14.1 and tokenizers==0.21.4, run

~~~bash
OPENBLAS_NUM_THREADS=2 python -m src.acl_validation.replay_followups
python -m src.acl_validation.followup_tables
~~~

The [replay script](../../src/acl_validation/replay_followups.py) checks member hashes, restores the original source bundles in a temporary directory and runs the packaged CPU verifiers. It also recalculates layer-specific calibration and checks all six audits. Allow 1 GB of temporary space. No paid inference or model downloads are required. The [paper instructions](../../paper/acl/validated/README.md) cover the earlier verifiers and PDF build.

The two exact [run bundles](bundles/) preserve the acquisition code, tests, specifications and frozen inputs as used. The bundle documentation describes the original job. Do not start a new worker for replay. For the five-study export, the decoder outputs permit statistical replay but not a fresh fit from the original raw states. For the ten-task export, skipped cells contain NaNs by design. Do not average them as zero.

Each results folder contains a provenance manifest with the original SHA-256 hashes and a checksum list for the repository copy. The largest raw arrays are stored as consecutive 10,000,000-byte parts with a shorter final part where needed. Concatenation restores each exact NPZ file. Only operating cost fields and worker budget clocks were omitted from the result metadata. Execution text is a filtered log excerpt. The archive transport hashes therefore differ after local repacking. The original statistical reports, data arrays, designs and scientific decisions are preserved.

The historical protocols and outputs remain available. Development templates were selected on 24 separate plain examples, following the initial prototype. The 240 evaluation items were kept separate. No semantic interpretation is inferred from failing controls. An isolated exploratory contrast cannot substitute for the joint decision rule.

The [12-item development pilot](../../results/acl_validation/prototype/) and [earlier exploratory checks](../../results/acl_validation/audits/#earlier-checks-retained-for-traceability) are documented separately to avoid pooling them with held-out estimates.
