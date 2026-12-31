"""Consistency checks across the released CPU tables and the archived inputs."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path("results/acl_validation")


def read(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


class OutputTests(unittest.TestCase):
    def test_recipe_join(self):
        metadata = {r["recipe"]: r for r in read("evidence/recipes.csv")}
        formats = {"eq": "joined", "eqcsp": "spaced", "prose": "prose"}
        rows = read("geometry/recipes.csv")
        self.assertEqual(len(metadata), 25)
        self.assertEqual(len(rows), 75)
        self.assertEqual({(r["recipe"], r["format"]) for r in rows},
                         {(name, fmt) for name in metadata for fmt in formats})
        for r in rows:
            source = metadata[r["recipe"]]
            self.assertAlmostEqual(float(r["beta"]), float(source[formats[r["format"]]]), delta=1e-7)
            self.assertEqual(int(source["stackexchange_paths"]) > 0, int(source["starcoder_paths"]) > 0)

    def test_sources(self):
        files = json.loads((ROOT/"evidence/provenance.json").read_text())["sha256"]
        for table in ("geometry/recipes", "geometry/cross_family", "geometry/matched_models", "training/inputs"):
            for r in read(table+".csv"):
                self.assertEqual(files.setdefault(r["path"],r["sha256"]), r["sha256"])
        for name, expected in files.items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), expected, name)

    def test_refits(self):
        for table, n in (("geometry",3723),("training",1722)):
            rows = read(table+"/layers.csv")
            self.assertEqual(len(rows), n)
            changed = [r for r in rows if float(r["log_error"]) >= 1e-6]
            self.assertEqual(len(changed), int(table == "geometry"))
            for r in changed:
                # Verify the one disagreement on the raw data with a dense,
                # independent correlation profile including both endpoints.
                self.assertIn("bigcode_starcoderbase-7b", r["path"])
                self.assertEqual((r["seed"], r["layer"]), ("45", "28"))
                with np.load(r["path"]) as z:
                    prefix = "fine_seed45_" if "fine_seed45_groups" in z else "seed45_"
                    use = np.isin(z[prefix+"groups"], [1,2,4,5,7,8])
                    x = np.log10(z[prefix+"targets"][use].astype(float))-1
                    y = z[prefix+"pc_scores"][28,use,0].astype(float)
                grid = np.linspace(-6,6,1201)
                pred = np.exp(grid[:,None]*x)
                pred[600] = x
                pred -= pred.mean(1,keepdims=True)
                score = (pred @ (y-y.mean()))**2 / (pred**2).sum(1)
                self.assertEqual(grid[score.argmax()], float(r["log_beta"]))
                self.assertGreater(score[0],score[-1])
