# Engineering smoke only

Files were generated on CPU with float32, Python 3.12.14, Torch 2.6.0+cpu, transformers 4.49.0, ai2-olmo 0.6.0, numpy 1.26.4, scipy 1.14.1 and tokenizers 0.21.4. These are neither GPU timings nor evaluation results. The archive tokenizer and reduced 300M model revision 9e3fe32a5d9d28bd67ee8cc5883f501b12520238 were used. File hashes for config and weights appear in hook.json.

plain.json and comparison.json are the output of ordering.run(model, tokenizer, True, save), using next.worker.atomic to serialize each record. hook.json checks the actual model on one held-out engineering item. To repeat with a local copy of that revision, run the following from the root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m next.cpu_smoke /path/to/local/snapshot /tmp/hook.json
```

An interrupted CPU attempt at the full engineering panel yielded no warp or mechanism study estimates. The focused check above tests model integration. A separate random OLMo test exercised the larger control flow. Neither replaces the CUDA pilot on all four models.
