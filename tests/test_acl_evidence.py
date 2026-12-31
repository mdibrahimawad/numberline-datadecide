"""Check counts, recipe support, signed decisions and the unscreened behaviour cohort."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.acl_validation.evidence import interval, partial, run, slopes


class EvidenceTest(unittest.TestCase):
    def test_constant_counts_and_bad_support(self):
        counts = np.column_stack([np.arange(10001), np.ones(10001)])
        counts[0, 1] = 9e6  # ignored by both estimators
        np.testing.assert_allclose(slopes(counts), [0,0], atol=1e-10)
        counts[99,0] = 98
        with self.assertRaises(ValueError):
            slopes(counts)

    def test_intervals(self):
        d = np.arange(5.) + 10
        m,lo,hi = interval(d)
        self.assertGreater(lo, 0)
        np.testing.assert_allclose(interval(-d), [-m,-hi,-lo])
        with self.assertRaises(ValueError):
            interval(d[:-1])

    def test_adjustment(self):
        s = np.arange(8)
        x = (-1.)**s
        self.assertAlmostEqual(partial(x+3*s,4*s-x,s), -1.)
        self.assertIsNone(partial(x,x,np.ones_like(x)))
        self.assertIsNone(partial(x,s,s))

    def test_reproduce(self):
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))

            def table(name):
                with (Path(tmp)/(name+".csv")).open() as f:
                    return list(csv.DictReader(f))

            rows = table("recipes")
            self.assertEqual(len(rows), 25)
            self.assertTrue(all((int(r["stackexchange_paths"])>0) == (float(r["starcoder"])>0) for r in rows))
            removed = sorted(int(r["removed"]) for r in table("matched_sources") if int(r["removed"]))
            self.assertEqual(removed, [26,93])
            stats = {r["format"]:r for r in table("associations") if r["subset"]=="all"}
            for fmt, value in [("joined",-.03025), ("spaced",.10420), ("prose",-.18255)]:
                self.assertAlmostEqual(float(stats[fmt]["partial_alpha"]),value,places=4)
            for r in table("exclusions"):
                if r["omitted"]=="lineage:dolma":
                    self.assertEqual((r["share_r"],r["partial_alpha"]), ("",""))
            self.assertEqual(len(table("public_models")),23)
            self.assertEqual(len(table("e21b_prompt_seeds")),100)
            verdict = {r["contrast"]:r for r in table("e21b_verdicts") if r["group"]=="separate"}
            self.assertEqual(verdict["planned_joined_minus_spaced"]["planned_result"], "fail")
            self.assertEqual(verdict["planned_joined_minus_spaced"]["above_zero"], "2")
            self.assertEqual(verdict["reported_spaced_minus_joined"]["above_zero"], "7")
            beh = table("behavior")
            self.assertEqual(len(beh),11)
            self.assertEqual({r["model"] for r in beh if float(r["gap_acc"])<0},
                             {"EleutherAI/pythia-12b","meta-llama/Llama-3.1-70B"})


if __name__ == "__main__":
    unittest.main()
