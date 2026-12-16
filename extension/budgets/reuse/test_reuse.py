import json
import unittest
import numpy as np
from study import ROOT,jobs,collect,holdout,lab
import report
import diagnose


class Reuse(unittest.TestCase):
    def test_selection(self):
        rows = report.replay()
        self.assertEqual(len(rows),5632)
        self.assertEqual(report.summarize(rows),json.loads((ROOT/'summary.json').read_text()))

    def test_diagnostics(self):
        result = json.loads((ROOT/'diagnostics.json').read_text())
        self.assertEqual(diagnose.plan(),result['planning'])
        self.assertEqual(diagnose.covariance_check(),result['covariance'])

    def test_seeds(self):
        bases = [b for _,_,b in jobs()]
        self.assertEqual(len(bases),512)
        self.assertTrue((np.diff(bases)>1040).all())

    def test_sampled_programs(self):
        rows,y = report.load()
        for j in (0,137,511):
            new = collect(jobs()[j])
            self.assertEqual(json.loads(json.dumps(new['methods'])),rows[j]['methods'])
            np.testing.assert_allclose(holdout(jobs()[j]),y[j],rtol=1e-10,atol=1e-12)
            i,age,seed = jobs()[j]
            p = rows[j]['methods']['adaptive'][0]
            case = lab.start(i,seed+1024,age)
            self.assertAlmostEqual(lab.path(i,case,p)-case[1],y[j,0,p])
