import unittest
import numpy as np
from runpod_jobs.acl_controls import N,jumps,summarize_pair


class ControlTests(unittest.TestCase):
    def test_shift(self):
        y=np.zeros((7,600+N*48))
        grid=y[:,600:].reshape(7,N,2,6,2,2)
        grid[:,:,0,2:4,0,0]=2
        grid[:,:,1,4:,1,0]=1
        np.testing.assert_allclose(jumps(y),[[0,2,0],[0,0,.5]])

    def test_joint_support(self):
        g=np.repeat(np.arange(10),10)
        n=10**(1+g/3)
        pc=np.tile(g.astype(float),(2,7,1))
        ok=np.ones((2,len(g)),bool)
        ok[0,g==4]=False
        r=summarize_pair(pc,ok,n,g)
        self.assertNotIn("joined",r["joint"])
        self.assertAlmostEqual(r["all"]["joined"]["p3"],.5)

    def test_token_controls(self):
        from src.acl_validation.token_control import OUT
        import csv
        with OUT.open() as f:
            rows={r["panel"]:r for r in csv.DictReader(f)}
        self.assertEqual(rows["positive_arguments"]["changed_digit_positions"],"0")
        self.assertEqual(rows["negative_arguments"]["changed_digit_positions"],"10000")
        self.assertEqual(rows["archived_prefixes"]["sites"],"0")
