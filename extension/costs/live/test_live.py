import json
import unittest
import numpy as np
import session as s
import analysis
import replay_cpu


class FeedbackTest(unittest.TestCase):
    def test_protocol(self):
        jobs = analysis.recorded(False)
        self.assertEqual(len(jobs), 40)
        seen = set()
        for block in range(10):
            cells = [j for j in jobs if j['block'] == block]
            self.assertEqual({j['key'] for j in cells}, {cells[0]['key']})
            self.assertEqual({(j['known'], j['feedback']) for j in cells},
                             {(k, f) for k in (True, False) for f in (True, False)})
            for test in (False, True):
                seeds = set(s.seeds(block, test))
                self.assertFalse(seen & seeds)
                seen.update(seeds)
        self.assertEqual(len(seen), 3200)
        for j in jobs:
            for msg in j['messages'][2::2]:
                self.assertEqual('Score' in msg, j['feedback'])
                self.assertEqual('minimizers' in msg, j['feedback'])
            self.assertEqual('A=' in j['messages'][0], j['known'])

    def test_selector_and_exact_ties(self):
        rows = [dict(total=t, multiplicity=m) for t, m in [(4, 1), (5, 4), (5, 2), (5, 2)]]
        self.assertIs(s.winner(rows), rows[2])
        self.assertEqual(analysis.exact([1, 1, 0]), 0.5)
        self.assertEqual(analysis.exact([1, -1]), 1)
        self.assertEqual(analysis.exact([0, 0]), 1)

    def test_means_and_sign_flips(self):
        jobs = analysis.recorded(False)
        scores = json.loads((s.HERE / 'test.json').read_text())
        summary = json.loads((s.HERE / 'summary.json').read_text())
        gaps = {}
        for job in jobs:
            key = job['block'], job['known']
            value = sum(scores[str(job['block'])+'-'+job['plan']])
            gaps[key] = gaps.get(key, 0) + (value if job['feedback'] else -value)
        d = np.asarray(list(gaps.values()))
        self.assertAlmostEqual(d.mean()/s.N_TEST/np.sqrt(10), summary['primary'][0], places=6)
        totals = np.zeros(1, dtype=int)
        for v in d:
            totals = np.r_[totals-v, totals+v]
        self.assertEqual((abs(totals) >= abs(d.sum())).mean(), summary['exact_p'])
        self.assertGreater(replay_cpu.summary(jobs, s.HERE / 'replay_cpu.json')['visible_ms'], 0)
