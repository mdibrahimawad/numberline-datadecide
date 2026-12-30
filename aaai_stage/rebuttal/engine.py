"""Generation and hidden-state backends for the rebuttal probes.

Generation (the correct-output filter, the comparison scoring) goes through vLLM when the
architecture is supported, so every pending prompt of every seed and condition is submitted
in one call and scheduled with continuous batching. Hidden states always come from Hugging
Face: vLLM does not expose intermediate residual-stream states, and the HF pass is one
forward per accepted prompt. Prompts are batched only with prompts of the same token length,
so there is no padding and every state equals the single-prompt state of the paper's code.

Both backends receive token ids, not strings, so tokenization (BOS handling, slow/fast
tokenizer) is decided once in probe.py, exactly as src.geometry._tokenize_prompt does it.
"""

from __future__ import annotations

import gc
import json
import re
from collections import defaultdict
from typing import Sequence

import numpy as np

try:  # registers the hf_olmo model type (DataDecide, Paloma) where ai2-olmo is installed
    import hf_olmo  # noqa: F401
except ImportError:
    pass

FIRST_INTEGER = re.compile(r"[-+]?\d+")

# Architectures vLLM can serve (vllm/model_executor/models/registry.py). hf_olmo
# (DataDecide, Paloma: "OLMoForCausalLM") and custom-code BTLM are not among them.
VLLM_ARCHITECTURES = {
    "LlamaForCausalLM", "LLaMAForCausalLM", "FalconForCausalLM",
    "GPTNeoXForCausalLM", "GPTBigCodeForCausalLM", "OlmoForCausalLM", "Olmo2ForCausalLM",
    "Olmo3ForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM", "GPT2LMHeadModel",
}


def architecture(model: str, revision: str | None, trust_remote_code: bool) -> str:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
    return (getattr(cfg, "architectures", None) or ["?"])[0]


def by_length(ids: Sequence[Sequence[int]], batch: int):
    """Index batches of equal-length sequences (no padding needed)."""
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, x in enumerate(ids):
        buckets[len(x)].append(i)
    for idx in buckets.values():
        for s in range(0, len(idx), batch):
            yield idx[s:s + batch]


class VLLMGenerator:
    def __init__(self, model: str, revision: str | None, *, tokenizer, dtype: str = "float16",
                 trust_remote_code: bool = False, gpu_memory_utilization: float = 0.85,
                 tensor_parallel_size: int = 1, max_model_len: int = 2048, enforce_eager: bool = True,
                 enable_prefix_caching: bool = True):
        from vllm import LLM

        self.tokenizer = tokenizer
        self.llm = LLM(model=model, revision=revision, tokenizer=model, tokenizer_revision=revision,
                       dtype=dtype, trust_remote_code=trust_remote_code, seed=0,
                       gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len,
                       enable_prefix_caching=enable_prefix_caching, skip_tokenizer_init=False,
                       # each run generates only seconds of tokens: torch.compile and CUDA-graph
                       # capture (~20-25 s per model) cost more than they save
                       enforce_eager=enforce_eager)

    def greedy(self, ids: list[list[int]], max_new: list[int] | int) -> list[str]:
        """Greedy continuations, decoded with the HF tokenizer exactly like
        src.geometry._generate_response (skip_special_tokens=True, stripped)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        if isinstance(max_new, int):
            max_new = [max_new] * len(ids)
        params = [SamplingParams(temperature=0.0, max_tokens=m, detokenize=False) for m in max_new]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids], params, use_tqdm=False)
        return [self.tokenizer.decode(list(o.outputs[0].token_ids), skip_special_tokens=True).strip()
                for o in outs]

    def continuation_logprobs(self, ids: list[list[int]], n_cont: list[int]) -> list[float]:
        """Sum of log p(token | prefix) over the last n_cont[i] tokens of ids[i]."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, detokenize=False)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids], sp, use_tqdm=False)
        res = []
        for o, x, k in zip(outs, ids, n_cont):
            lp = o.prompt_logprobs  # list aligned with x; entry 0 is None
            res.append(float(sum(lp[t][x[t]].logprob for t in range(len(x) - k, len(x)))))
        return res

    def close(self) -> None:
        del self.llm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class HFGenerator:
    """Fallback for architectures vLLM cannot load (hf_olmo, BTLM): batched greedy
    generation with the KV cache, equal-length batches only."""

    def __init__(self, model, tokenizer, device, batch: int = 128):
        self.model, self.tokenizer, self.device, self.batch = model, tokenizer, device, batch

    def greedy(self, ids: list[list[int]], max_new: list[int] | int) -> list[str]:
        import torch

        if isinstance(max_new, int):
            max_new = [max_new] * len(ids)
        out: list[str] = [""] * len(ids)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None \
            else self.model.config.eos_token_id
        with torch.no_grad():
            for idx in by_length(ids, self.batch):
                x = torch.tensor([ids[i] for i in idx], device=self.device)
                gen = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                          max_new_tokens=max(max_new[i] for i in idx), pad_token_id=pad,
                                          use_cache=True)
                for row, i in enumerate(idx):
                    new = gen[row, x.shape[1]:x.shape[1] + max_new[i]].tolist()
                    out[i] = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        return out

    def continuation_logprobs(self, ids: list[list[int]], n_cont: list[int]) -> list[float]:
        import torch

        res = [0.0] * len(ids)
        with torch.no_grad():
            for idx in by_length(ids, self.batch):
                x = torch.tensor([ids[i] for i in idx], device=self.device)
                logp = torch.log_softmax(self.model(input_ids=x).logits.float(), dim=-1)
                for row, i in enumerate(idx):
                    T = x.shape[1]
                    pos = torch.arange(T - n_cont[i], T, device=self.device)
                    res[i] = float(logp[row, pos - 1, x[row, pos]].sum())
        return res

    def close(self) -> None:
        pass


def load_hf(model: str, revision: str | None, *, dtype: str = "float16", trust_remote_code: bool = False,
            device_map: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    kw = dict(torch_dtype=torch_dtype, revision=revision, trust_remote_code=trust_remote_code)
    if device_map:
        kw["device_map"] = device_map
    m = AutoModelForCausalLM.from_pretrained(model, **kw)
    if not device_map:
        m = m.to("cuda" if torch.cuda.is_available() else "cpu")
    m.eval()
    if hasattr(m.config, "use_cache"):
        m.config.use_cache = False
    return m


def last_token_states(model, ids: list[list[int]], batch: int = 64) -> np.ndarray:
    """(n_layers + 1, n_prompts, d) float32 last-token states; index 0 is the embedding
    output, as in src.geometry.collect_hidden_states."""
    import torch

    dev = next(model.parameters()).device
    result = None
    with torch.no_grad():
        for idx in by_length(ids, batch):
            x = torch.tensor([ids[i] for i in idx], device=dev)
            hs = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True,
                       use_cache=False).hidden_states
            h = torch.stack([s[:, -1, :] for s in hs]).float().cpu().numpy()
            if result is None:
                result = np.zeros((h.shape[0], len(ids), h.shape[2]), np.float32)
            result[:, idx, :] = h
    return result


def dump_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
