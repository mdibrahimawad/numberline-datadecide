import unittest

import numpy as np

from src.acl_validation import parsing as p


class ParsingTests(unittest.TestCase):
    def test_design(self):
        rows = list(p.trials(8101, len))
        self.assertEqual(len(rows), 4800)
        self.assertEqual(sum(r["compensate"] for r in rows), 2400)
        for i in range(0, len(rows), 8):
            group = rows[i:i+8]
            self.assertEqual(len(set(r["n"] for r in group)), 1)
            if group[0]["panel"] == "matched":
                self.assertEqual(len(set(len(r["prompt"]) for r in group)), 1)
            for a, b in zip(group[::2], group[1::2]):
                self.assertEqual(a["prompt"], b["prompt"].replace(";", ","))
        self.assertEqual(len(list(p.reference(8201))), 600)

    def test_direction_and_curvature(self):
        x = np.zeros((6, 4, 2))
        x[2:4, 1, 0] = 2
        m = p.components(x)
        np.testing.assert_equal(m["D"], [0, 2, 0, 0])
        self.assertEqual(m["H"], 2)
        self.assertEqual(m["B"], 3)
        x[2:4, :, 0] = np.arange(4)
        self.assertEqual(p.components(x)["B"], 0)
        r = {panel: {"R": m["R"]} for panel in p.PANELS}
        zero = {panel: {"R": np.zeros((3, 4, 2))} for panel in p.PANELS}
        out = p.contrasts({"no_code": [r]*5, "code": [zero]*5})
        self.assertEqual(out["matched"]["B_difference"]["mean"], 3)
        with self.assertRaises(ValueError):
            p.interval([0, 1])

    def test_reference_and_transfer(self):
        records = [*p.reference(8201), *p.reference(8301), *p.trials(8101, len)]
        truth = np.log10([r["n"] for r in records])
        states = np.stack([truth, np.sin(truth)], axis=1)
        res, pred = p.analyze_seed(records, states[None])
        self.assertGreater(res["validation"]["r_squared"], .99)
        self.assertAlmostEqual(res["matched"]["B"], 0)
        self.assertEqual(pred.shape, (1, 5400))

    def test_gate(self):
        import json
        import tempfile
        from pathlib import Path
        try:
            from modal_app.acl_parsing import gate
        except ModuleNotFoundError as exc:
            if exc.name == 'modal':
                self.skipTest("Modal SDK absent")
            raise
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sizes = ["300M", "1B"]
            args = (root, sizes, "full", 32, "abc", 5, 2)
            for size in sizes:
                with self.assertRaises(ValueError):
                    gate(*args)
                trial = dict(size=size, pilot=True, batch=32, sha256="abc", hourly=2, budget=5,
                             seconds={arm: dict(load_s=2, execute_s=1, rows=1024) for arm in ("code", "no_code")})
                (root/f"pilot_{size}.json").write_text(json.dumps(trial))
            self.assertEqual(gate(*args), sizes)
            trial.update(size="300M", pilot=False, scores_sha256=p.fingerprint(b"test"))
            (root/"full_300M.json").write_text(json.dumps(trial))
            (root/"scores_300M.npz").write_bytes(b"test")
            self.assertEqual(gate(*args), ["1B"])
            for budget in (.01, 31):
                with self.assertRaises(ValueError):
                    gate(root, sizes, "pilot", 32, "abc", budget, 2)

    def test_bias(self):
        y = np.arange(5)
        metrics = p.calibration(y+3, y)
        self.assertAlmostEqual(metrics["corr_squared"], 1)
        self.assertAlmostEqual(metrics["r_squared"], -3.5)
