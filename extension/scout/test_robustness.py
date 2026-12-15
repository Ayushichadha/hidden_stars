import unittest
import json
import numpy as np
from robustness import cross_seed, HERE, read_data


class SensitivityTests(unittest.TestCase):
    def test_other_seeds(self):
        x=cross_seed()
        self.assertEqual([row['k'] for row in x],[6,4,6])
        self.assertTrue(all(row['adaptive_pp']<0 for row in x))

    def test_block_removal(self):
        data=json.loads((HERE/'robustness.json').read_text())
        ids,_,y,v=read_data()
        for r in data['refit']:
            keep=~np.isin(ids//110,r['excluded'])
            self.assertEqual(int(keep.sum()),r['n'])
            self.assertEqual(int(v[keep].sum()),r['valid'])
            self.assertEqual(int(y[keep,3].sum()),r['correct']['clock'])
            for key in ('trees','score'):
                self.assertAlmostEqual(r['gain_pp'][key],100*(r['correct'][key]-r['correct']['clock'])/r['valid'])
