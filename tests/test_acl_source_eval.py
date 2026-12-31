import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.acl_validation import source_eval as ev


def fake(prompts):
    # Deterministic failures depend on context, not just number.
    out = []
    for p in prompts:
        n = int(p.split(",")[-1][:-1])
        ok = int(p.split("=")[0]) % 3
        out.append((n if ok else 0, str(n if ok else 0)))
    return out


class SourceEval(unittest.TestCase):
    def test_matches_original_filter(self):
        rows = ev._draw(fake, k=4, limit=4)
        for seed in ev.SEEDS:
            with patch.object(ev.fine, "generate_first_integers",
                              side_effect=lambda _a, _b, _c, p, _d, _e: fake(p)):
                prompts, *_ = ev.fine.filtered_prompts(None, None, None, seed, 4, 8, 4, 64)
            ids = np.flatnonzero(rows["ok"] & (rows["seed"] == seed))
            self.assertEqual(prompts, rows["prompt"][ids[np.argsort(rows["slot"][ids])]].tolist())

    def test_pc_matches_svd(self):
        for shape in [(12, 8), (8, 12)]:
            h = np.random.default_rng(11).normal(size=shape)
            y, evr = ev._pc1(h)
            u, s, _ = np.linalg.svd(h-h.mean(0), full_matrices=False)
            np.testing.assert_allclose(np.abs(y), np.abs(u[:, 0]*s[0]))
            self.assertAlmostEqual(evr, s[0]**2/(s@s))

    @patch.object(ev, "K", 8)
    def test_summarize(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = {a: Path(folder) / (a+".npz") for a in ev.ARMS}
            for arm, path in paths.items():
                d = ev._draw(fake if arm == "11" else
                             lambda p: [(int(x.split(",")[-1][:-1]), "") for x in p], k=8)
                keep = (d["attempt"] == 0) | d["ok"]
                y = np.log10(d["target"][keep])
                states = np.tile(y[:, None], (7, 1, 3))
                np.savez(path, states=states, layers=ev.LAYERS, **d)
            result = ev.summarize(paths)
            json.dumps(result, allow_nan=False)
            for arm in paths:
                for mode in ("unfiltered", "filtered", "common"):
                    self.assertAlmostEqual(result[arm][mode]["beta"], 1, places=4)
                self.assertEqual(result[arm]["common"], result["11"]["common"])
            self.assertLess(result["11"]["copy"]["initial_rate"], 1)
            self.assertEqual(result["11"]["copy"]["failed_slots"], 0)
            self.assertEqual(result["11"]["unfiltered"], result["00"]["unfiltered"])
            d["prompt"][0] = "changed"
            np.savez(paths["11"], states=states, layers=ev.LAYERS, **d)
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                ev.summarize(paths)
            with self.assertRaisesRegex(ValueError, "four arms"):
                ev.summarize({})

    def test_missing_band_and_degenerate_states(self):
        d = ev._draw(fake, k=3, limit=1)
        states = np.ones((7, len(d["seed"]), 4))
        for mask in (d["group"] != 1, d["group"] >= 0):
            result = ev._readout(states, d["seed"], d["group"], d["target"], mask)
            self.assertIsNone(result["beta"])
            self.assertIsNone(result["p3"])
