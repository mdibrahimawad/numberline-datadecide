import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.acl_validation.geometry import G, SEEDS, curve, fit, measure, middle, profile
from src.beta_fine import fit_continuous


class GeometryTest(unittest.TestCase):
    def test_layers(self):
        for depth, start, end in [(12,4,8), (16,5,11), (32,10,22)]:
            self.assertEqual(middle(depth), range(start, end+1))

    def test_scalar(self):
        x = np.linspace(0.3, 2.7, 101)
        for b in (-2., -0.34, 0., np.log(10), 6.2):
            y = 7 - 3*curve(x, b)
            r = fit(x, y)
            self.assertAlmostEqual(r['log_beta'], min(b, 6), delta=1e-5)
            self.assertAlmostEqual(r['log_beta'], np.log(fit_continuous(x,y)[0]), delta=1e-5)
        self.assertFalse(fit(x, np.ones_like(x))['converged'])

    def test_position(self):
        g = np.repeat(G, 10)
        x = g/3
        y = x[:,None].copy()
        a = profile(x,g,y)
        self.assertAlmostEqual(a['p3'], .5)
        y[np.isin(g,[4,5])] += .3
        b = profile(x,g,y)
        c = profile(x,g,3-4*y)
        for key in ('p3','beta','beta_no3','excess'):
            self.assertAlmostEqual(b[key], c[key], delta=1e-8)
        self.assertGreater(b['p3'],a['p3'])
        self.assertGreater(b['excess'], .1)
        self.assertAlmostEqual(a['beta_no3'],b['beta_no3'])

    def test_support(self):
        arrays = {}
        for seed in SEEDS:
            g = np.repeat(G, 3)
            if seed==47:
                g = g[g!=5]
            p = f'seed{seed}_'
            arrays[p+'groups'] = g
            arrays[p+'targets'] = 10**(1+g/3)
            arrays[p+'pc_scores'] = np.tile(g[None,:,None],(13,1,1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'scores.npz'
            np.savez(path,**arrays)
            m = measure(path)
            self.assertTrue(np.isnan(m['p3']))
            self.assertEqual(m['min_count'],0)
            self.assertEqual(m['min_count_no3'],3)
            self.assertAlmostEqual(m['beta_no3'],1,delta=1e-5)
