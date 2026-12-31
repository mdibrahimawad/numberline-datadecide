import unittest
import numpy as np
from src.acl_validation.specificity import panels, records
from src.e19_mech import prompts


class SpecificityTests(unittest.TestCase):
    def test_table(self):
        rows = list(panels())
        self.assertEqual(len(rows), 85)
        expected = [float(r["beta"]) for r in records("interaction")]
        actual = [x-y for (stage,_,_,test,tag),_,x,y in rows
                  if (stage,test,tag)==("e20","eqsemi","t100")]
        np.testing.assert_allclose(actual,expected,atol=1e-7)
        for size,n,mean in [("300M",5,.06968318),("1B",3,.29069567)]:
            v=[x-y for key,_,x,y in rows if key==("e18",size,"code_commasp","prose","t100")]
            self.assertEqual(len(v),n)
            self.assertGreater(min(v),0)
            self.assertAlmostEqual(np.mean(v),mean)

    def test_last_space(self):
        for seed in (45,46,47):
            a,n,c=prompts("eq",seed)
            b,m,d=prompts("eqlastsp",seed)
            np.testing.assert_array_equal(n,m)
            np.testing.assert_array_equal(c,d)
            self.assertEqual([", ".join(s.rsplit(",",1)) for s in a],b)
