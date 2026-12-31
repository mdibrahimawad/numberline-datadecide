# Semantic cue experiment · 31 December 2026

**Inconclusive at both sizes.** All 48 panel-level comprehension checks fell below 60% (range 48.8–52.7%). Even the plain and delimited questions gave 48.8–51.0% accuracy. The checkpoints assigned high probability to the answer labels but could not reliably compare unambiguous values in this task. Neither size qualifies for interpretation of the neutral-cue recipe difference.

[Protocol](../../../experiments/acl_validation/SEMANTIC.md) · [Control figure](../../../paper/acl/validated/semantic.pdf) · [All panels, templates and contrasts](semantic.json)

| Checkpoint | Yes + No mass | Both correct, main | Both correct, replication | Adjusted log odds × 1,000 [95% interval] |
|---|---:|---:|---:|---:|
| 300M reduced | 99.4% | 8.6% | 4.1% | −0.114 [−0.221, −0.007] |
| 300M full | 97.2% | 6.4% | 4.1% | +0.107 [−0.173, +0.392] |
| 1B reduced | 97.1% | 2.5% | 3.7% | −0.159 [−0.438, +0.115] |
| 1B full | 99.4% | 8.2% | 7.8% | −0.066 [−0.246, +0.129] |

Reduced means the no_code recipe, which excludes dedicated StarCoder and StackExchange. Full means code. Both correct requires correct answers under both single and pair cues on the same switch trial. The required rate was over 50% in each panel. The adjusted effect subtracts the stable-trial cue gap from the switch-trial gap, orienting log odds toward greater. Intervals resample entire blocks within templates 4,000 times at fixed checkpoints. Only the 300M reduced interval excludes zero, in the opposite direction to the prediction. The failed controls preclude a semantic conclusion either way. Earlier boundary sensitivity remains a separate result.

## Reproduction

Run from the repository root with the dependencies in runpod_jobs/acl_requirements.txt.

~~~bash
python -m src.acl_validation.verify_semantic
python -m unittest discover -s tests -p 'test_acl_semantic*.py'
~~~

The verifier reads the original JSON and four float32 arrays of shape (10240, 2) in Yes, No order. It checks revision metadata, SHA-256 digests, valid probabilities, regenerated prompt metadata, aligned suffixes, arithmetic truth labels, paired contrasts and frozen decisions without loading a model. The raw input digest and score hashes are in semantic.json. The verification uses the canonical [scorer](../../../src/acl_validation/semantic.py), identical to the archived copy at commit 2092b6a. The uploaded environment is in environment.txt. The original semantic-results.tar.gz SHA-256 was e0114b2a5b667d96ed9c573fcb2453340257de701567e680596fab7b0140cf82.

Offline regeneration from the scores reproduced all summary fields exactly except mean answer mass for 300M reduced, which differed by 5.96 × 10⁻⁸ across NumPy environments. The original JSON is preserved. This verifies arithmetic and internal provenance. It does not independently rerun inference.
