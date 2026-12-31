import csv
from pathlib import Path
import unittest
import numpy as np
from src.acl_validation.prefix_check import jump
from src.acl_validation.reviewer import OUT


class ReviewTests(unittest.TestCase):
    def test_format_grid(self):
        with (OUT/"formats.csv").open() as stream:
            data={(r["fmt"],int(r["threshold"])):r for r in csv.DictReader(stream)}
        self.assertEqual(len(data),30)
        for name,threshold in data:
            self.assertLessEqual(int(data[name,100]["n"]),int(data[name,1]["n"]))
        self.assertEqual(data["prose",1]["n"],"14")
        self.assertEqual(data["eqsemi",100]["interaction_positive"],"9")
        with (OUT/"trajectory.csv").open() as stream:
            self.assertEqual([int(r["min_count"]) for r in csv.DictReader(stream)],
                             [3,47,70,87,100,100,100,100])

    def test_prefix_masks(self):
        y=np.zeros((7,5400))
        grid=y[:,600:].reshape(7,50,2,6,4,2)
        grid[:,:5,0,2:4,1,0]=2
        grid[:,:,1]=30
        self.assertAlmostEqual(jump(y,np.arange(50)<5),2)
        self.assertAlmostEqual(jump(y,np.arange(50)>=5),0)
        self.assertAlmostEqual(jump(y,np.ones(50,bool)),.2)
