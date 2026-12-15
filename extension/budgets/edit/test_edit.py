import csv
import json
import unittest

import numpy as np
import study
from report import summarize

ROOT = study.ROOT


class Archive(unittest.TestCase):
    def test_replay(self):
        seen = set()
        for line in (ROOT/'logs.jsonl').read_text().splitlines():
            r = json.loads(line)
            key = r['block'], r['method'], r['design']
            self.assertNotIn(key, seen)
            seen.add(key)
            z = study.trial(*key)
            self.assertEqual(r['choices'], z['choices'])
            self.assertEqual(len({t['p'] for t in r['rows']}),6)
            for x,y in zip(r['rows'], z['rows'], strict=True):
                self.assertEqual(x['p'], y['p'])
                self.assertEqual(x['parent'], y['parent'])
                for k in ('gain','check'):
                    self.assertAlmostEqual(x.get(k,0), y.get(k,0), places=12)
        self.assertEqual(seen,{(b,m,d) for b in range(500,692) for m in study.EDIT for d in study.DESIGN})

    def test_test_scores(self):
        with (ROOT/'heldout.csv').open() as f:
            for r in csv.DictReader(f):
                b = int(r['block'])
                job = dict(block=b, prepared=bool(b%2), shared=True)
                _, v, _ = study.lab.run(r['program'], job, phase=2, n=128)
                self.assertAlmostEqual(float(v.mean()),float(r['score']),places=12)

    def test_summary(self):
        saved = json.loads((ROOT/'summary.json').read_text())
        for k, items in summarize().items():
            for name, value in items.items():
                np.testing.assert_allclose(saved[k][name], value, atol=1e-12)
