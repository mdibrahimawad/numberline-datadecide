import unittest
import numpy as np
from src.acl_validation import semantic as s


def oracle():
    labels = []
    for i, r in enumerate(s.prompts()):
        single = r['cell'] in ('plain','single','neutral')
        value = 1000 * r['x'] * single + r['y']
        yes = (value > r['threshold']) != r['reverse']
        labels.append([int(yes)-1, -int(yes)])
    return np.asarray(labels, dtype=float)


class SemanticTest(unittest.TestCase):
    def test_matching(self):
        rows = list(s.prompts())
        self.assertEqual(len(rows), np.prod(s.SHAPE))
        for i in range(0, len(rows), 5):
            self.assertEqual(len({r['prompt'].rsplit(': ', 1)[1] for r in rows[i:i+3]}), 1)
            self.assertEqual(tuple(r['cell'] for r in rows[i:i+5]), s.CELLS)

    def test_oracle(self):
        result = s.report(oracle())
        self.assertTrue(result['passes'])
        self.assertEqual(result['adjusted_ci'], [2,2,2])
        self.assertEqual(result['neutral_quantity_ci'], [1,1,1])

    def test_shortcuts_fail(self):
        scores = oracle().reshape(*s.SHAPE, 2)
        # Cue-only predictions on joined strings, perfect explicit controls.
        scores[..., 0, :] = scores[:, :, :, :1, :, 0, :]
        scores[..., 1, :] = scores[:, :, :, :1, :, 1, :]
        self.assertFalse(s.report(scores.reshape(-1, 2))['controls_pass'])
        self.assertFalse(s.report(np.zeros_like(scores.reshape(-1, 2)))['passes'])
        with self.assertRaises(ValueError):
            s.report(scores.reshape(-1, 2)[:-1])
