import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import analyze as a
import lab


class Research(unittest.TestCase):
    def test_assignments_and_splits(self):
        jobs = list(lab.design().values())
        seen = set()
        for i in range(0,48,2):
            self.assertEqual({j['shared'] for j in jobs[i:i+2]}, {True,False})
            for phase in (0,1,2):
                values = {lab.seed(j,t,phase) for j in jobs[i:i+2] for t in range(6 if phase!=2 else 1)}
                self.assertEqual(len(values), 6 if phase!=2 else 1)
                self.assertFalse(seen & values)
                seen.update(values)
        self.assertEqual(len(list(a.lists())), 144)

    def test_randomization(self):
        for d in [[0.0]*3, [2., 3., 0., -3.], [.14,.02,-.06,.02,.12]]:
            ref = np.mean([abs(np.dot(signs,d)) >= abs(sum(d))-1e-12
                           for signs in itertools.product((-1,1),repeat=len(d))])
            self.assertAlmostEqual(a.exact(d),ref)

    def test_replay(self):
        import contextlib, io
        a.verify('scores.sha256')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            a.main(Path(tmp))
            actual = json.loads((Path(tmp)/'summary.json').read_text())
            expected = json.loads((lab.ROOT/'summary.json').read_text())
            for m, stats in actual.items():
                for k, v in stats.items():
                    if isinstance(v,dict):
                        for col,data in v.items():
                            np.testing.assert_allclose(data,expected[m][k][col],atol=1e-12)
                    else:
                        np.testing.assert_allclose(v,expected[m][k],atol=1e-12)
