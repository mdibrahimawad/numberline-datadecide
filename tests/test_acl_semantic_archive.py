import unittest

from src.acl_validation.verify_semantic import verify


class SemanticArchiveTest(unittest.TestCase):
    def test_frozen_outcomes(self):
        models = verify()
        self.assertEqual(len(models), 4)
        for model in models.values():
            self.assertFalse(model["controls_pass"])
            self.assertFalse(model["passes"])
            for panel in ("main", "replication"):
                row = model["panels"][panel]
                self.assertLess(max(row["checks"].values()), .60)
                self.assertLess(row["switch_both_correct"], .50)
