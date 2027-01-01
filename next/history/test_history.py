import itertools
import random

import numpy as np
from recheck import beta, certified, originals, summarize


def test_fit():
    targets = np.geomspace(20, 4500, 180)
    x = np.log10(targets) - 1
    for b in (0.4, 1.0, 1.1, 10.0):
        y = x if b == 1 else b**x
        for sign in (1, -1):
            assert abs(beta(targets, sign * y + 100) - b) < 1e-5


def test_sign():
    for n in (3, 5):
        assert summarize([1] * n)["exact_two_sided_sign"] == 2.0 ** (1 - n)


def test_retries():
    # Synthetic exhaustive subset patterns, including duplicate targets, prompt collisions, retries.
    rng = random.Random(98)
    initial = [(str(i), i % 2) for i in range(7)]
    for counts in itertools.product(range(3), repeat=7):
        examples, final = [], []
        for j in range(max(counts)):
            for i, r in enumerate(counts):
                if r > j:
                    examples.append(
                        {"prompt": initial[i][0] if j == 0 else str(rng.randrange(8))}
                    )
        for i, r in enumerate(counts):
            final.append(initial[i][1] if not r else rng.randrange(2))
        stats = dict(
            examples=examples[:3], tried=sum(counts) + 7, accepted=7, failed_slots=0
        )
        keep, possible = certified(initial, final, stats, bounds=True)
        assert np.all(possible | (np.array(counts) > 0))
        assert not np.any(keep & (np.array(counts) > 0))


def test_seed():
    assert len({p for p, t in originals(45)}) == 1000
