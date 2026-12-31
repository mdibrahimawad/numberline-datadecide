import unittest
import numpy as np
from src.acl_validation import source_trial as s


class Trial(unittest.TestCase):
    def test_counterfactual(self):
        base=np.arange(4*8*3).reshape(4,8,3)
        arrays=base, base[:,0]+100, base[:,1]+200
        a,b,c,d=[s.mix(arrays,k,4) for k in s.ARMS]
        np.testing.assert_array_equal(a,base)
        np.testing.assert_array_equal(b[:,1:],c[:,1:])
        np.testing.assert_array_equal(d[:,0],b[:,0])
        np.testing.assert_array_equal(d[:,1],c[:,0])
        np.testing.assert_array_equal(d[:,2:],a[:,2:])
        self.assertEqual(s.contrasts(dict(zip(s.ARMS,[0,4,1,7])))['interaction'],2)

    def test_limits(self):
        self.assertEqual(s.budget(51000,.1,15),8192)
        with self.assertRaises(RuntimeError):
            s.budget(3,1,1)
        with self.assertRaises(ValueError):
            s.report([{}]*4)

    def test_contrasts(self):
        blocks=[{a:{m:dict(beta=b,p3=None) for m in ['common','filtered','unfiltered']}
            for a,b in zip(s.ARMS,[0,2+i,1,3+i])} for i in range(5)]
        out=s.report(blocks)
        self.assertEqual(out['unfiltered_beta']['swap']['mean'],3)
        self.assertTrue(out['filtered_p3']['unavailable'])
