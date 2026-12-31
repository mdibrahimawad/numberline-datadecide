import csv
import unittest
import numpy as np
from src.acl_validation.training import GROUPS, OUT, decision20, decision21, match, summarize
from src.e20_review import THOUSANDS, DIGIT_COMMA_SPACE_DIGIT


class TrainingTests(unittest.TestCase):
    def test_pair_summary(self):
        v = summarize([-1., 2., 5.])
        self.assertEqual((v["positive"], v["negative"], v["mean"]), (2, 1, 2))
        self.assertEqual((v["loo_min"], v["loo_max"]), (.5, 3.5))
        for x in ([1], [1, np.nan], [[1, 2], [3, 4]]):
            with self.assertRaises(ValueError):
                summarize(x)

    def test_alignment(self):
        g = np.repeat(GROUPS, 2)
        t = np.arange(len(g))
        w = t.copy()
        w[0] += 1
        self.assertEqual(sum(match((t, g), (w, g))), 11)
        with self.assertRaises(ValueError):
            match((t, g), (t, g[::-1]))
        with self.assertRaises(ValueError):
            match((t, g), (t+1, g))

    def test_decisions(self):
        self.assertEqual(decision20([.02]*3,[.01]*3), "failed replication")
        self.assertEqual(decision20([.06]*3,[.035]*3), "inconclusive")
        self.assertEqual(decision20([.1]*3,[.08]*3), "format exposure")
        self.assertEqual(decision20([.1]*3,[.01]*3), "comma")
        self.assertEqual(decision21([.01]*3,[.05]*3), "no conclusion")
        self.assertEqual(decision21([.125]*3,[.25]*3), "supported")
        self.assertEqual(decision21([.1875]*3,[.25]*3), "not supported")
        self.assertEqual(decision21([.1,0,0],[.1,.3,.3]), "inconclusive")

    def test_regex_does_not_identify_meaning(self):
        for x in ("f(2,482)", "a2,482", "2,482 people"):
            self.assertTrue(THOUSANDS.search(x))
        self.assertFalse(DIGIT_COMMA_SPACE_DIGIT.search("2,\t482"))

    def test_archived_pairs(self):
        with (OUT/"summary.csv").open() as f:
            values = {(r["label"], r["size"], r["fmt"], r["metric"]):r for r in csv.DictReader(f)}
        for size, n, beta, slot in [("300M",5,.080076,.09701),("1B",3,.26797,.2690)]:
            for metric, expected in [("beta",beta), ("slot_beta",slot)]:
                v = values["joined-spaced",size,"eq",metric]
                self.assertEqual(int(v["positive"]), n)
                self.assertAlmostEqual(float(v["mean"]), expected, delta=.0001)
        with (OUT/"layers.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({(v["path"], v["prompt_seed"], v["layer"]) for v in rows}), 82*21)
        self.assertLess(max(float(v["log_error"]) for v in rows), 1e-6)

    def test_competing_outer_fits(self):
        with (OUT/"leave_band.csv").open() as f:
            rows = [float(r["excess_delta"]) for r in csv.DictReader(f)
                    if r["omitted"]=="8" and r["label"]=="joined-spaced" and r["size"]=="300M"]
        np.testing.assert_allclose(rows, [-.0765,-.2160,-.1944,-.1722,.0759], atol=.0001)
