import sys
from pathlib import Path

import numpy as np

from design import TASKS, check, load, sha
from inference import get_model, score

if __name__ == "__main__":
    path = Path(sys.argv[1])
    check(
        sha(path / "model.safetensors")
        == "77fc4a579ae003172d7ba74b85c9e21dc1fc41d9e1d2301743e4b5235b8f2fdf",
        "Unexpected development model",
    )
    model = get_model("300M_no_code", "cpu", path)
    a = score(model, load()[:2400], 8).reshape(12, 10, 5, 4, 2)
    np.save("development.npy", a)
    for name, x in zip(TASKS, a.transpose(1, 0, 2, 3, 4)):
        print(name, (x[:, :, :, 0].argmax(-1) == [0, 1, 1, 1, 0]).sum(0))
