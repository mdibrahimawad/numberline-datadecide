"""Short engineering checks for one locally downloaded, hash-pinned 300M reduced model."""

import sys
from pathlib import Path

import numpy as np
import torch

from next import mechanism, warp, worker


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model, meta = worker.load("300M_no_code", "cpu", sys.argv[1])
    tok = worker.tokenizer()
    prompt = warp.design(tok, True)[2][0]["text"]
    clean = warp.infer(model, tok, [prompt])
    delta = np.full_like(clean[:, 0], 0.001)
    edited = warp.infer(model, tok, [prompt], delta)
    np.testing.assert_allclose(edited[:, 0], clean[:, 0] + delta, atol=2e-5, rtol=2e-5)
    undo = warp.infer(model, tok, [prompt], delta, undo=True)
    np.testing.assert_allclose(undo, clean, atol=2e-4, rtol=1e-4)
    print("layer 5 and undo passed", flush=True)
    item = mechanism.design(tok, True)[:1]
    outputs = {}
    for route in ["residual", "attention", "mlp"]:
        data = mechanism.collect(model, item, [0, 1], route)
        outputs[route] = {k: v.tolist() for k, v in data.items()}
        print(route, "passed", flush=True)
    np.testing.assert_allclose(
        outputs["attention"]["restore"],
        outputs["residual"]["restore"],
        rtol=2e-5,
        atol=5e-5,
    )
    worker.atomic(
        Path(sys.argv[2]),
        dict(
            model=meta, engineering_only=True, prompt=prompt, item=item, outputs=outputs
        ),
    )


if __name__ == "__main__":
    main()
