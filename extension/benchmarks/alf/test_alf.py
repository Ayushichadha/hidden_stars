"""Read-only tests of the ALFWorld release. No simulator, network or model calls."""
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
STOPS = (0, 2, 4, 6, 8, 50)


class OfflineALF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE / 'choices.csv').open(newline='') as f:
            cls.rows = list(csv.DictReader(f))
        cls.report = json.loads((HERE / 'results.json').read_text())
        with np.load(HERE / 'unseen.npz') as data:
            cls.test = dict(data)

    def test_archive_coverage(self):
        with np.load(HERE / 'seen.npz') as data:
            seen = dict(data)
        self.assertFalse(set(seen['scene']) & set(self.test['scene']))
        self.assertEqual(set(self.test['scene']), {10, 219, 308, 424})
        for data, n in [(seen, 140), (self.test, 134)]:
            x, t = data['x'], data['times']
            self.assertEqual(x.shape, (n, 5, 25))
            self.assertEqual(t.shape, (n, 6))
            self.assertTrue(np.all((t >= 1) & (t <= 51)))
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(set(data['kind']), {'heat', 'cool', 'clean', 'lamp', 'two', 'put'})
            for j, k in enumerate(STOPS[:-1]):
                done = t[:, -1] <= k
                np.testing.assert_array_equal(x[:, j, 0] < 0, done)
                self.assertTrue(np.all(x[done, j] == -1))
                self.assertTrue(np.all(t[done, j:] == t[done, -1:]))
        self.assertTrue(np.all(self.test['times'][:, -1] > 2))

    def test_outcomes_and_choices(self):
        self.assertEqual(len(self.rows), 134)
        for i, r in enumerate(self.rows):
            self.assertEqual((int(r['index']), int(r['scene']), r['task']),
                             (i, self.test['scene'][i], self.test['kind'][i]))
            np.testing.assert_array_equal([int(r[f'steps{k}']) for k in STOPS],
                                          self.test['times'][i])
        self.assertEqual(self.report['clock'], 50)
        for budget in (12, 20, 50):
            y = (self.test['times'] <= budget).astype(int)
            report = self.report[str(budget)]
            self.assertEqual(y.sum(0).tolist(), report['clocks'])
            self.assertEqual(y.max(1).sum(), report['oracle'])
            for name in ('immediate', 'at2', 'never', 'clock', 'reactive', 'trees', 'agent', 'repeat'):
                action = [STOPS.index(int(r[name])) for r in self.rows]
                won = y[np.arange(len(y)), action]
                diff = won - y[:, -1]
                saved = report[name]
                self.assertEqual(won.sum(), saved['solves'])
                self.assertEqual((diff > 0).sum(), saved['rescues'])
                self.assertEqual((diff < 0).sum(), saved['losses'])
                for column, group in [('kind', 'tasks'), ('scene', 'scenes')]:
                    for key in np.unique(self.test[column]):
                        mask = self.test[column] == key
                        self.assertEqual([mask.sum(), won[mask].sum(), diff[mask].sum()],
                                         saved[group][str(key)])

    def test_prompt_and_orders(self):
        # Reconstruct both card mappings independently, using the returned 1-based IDs.
        self.assertEqual(hashlib.sha256((HERE / 'prompt.txt').read_bytes()).hexdigest(),
                         'da0847e2443bd02bbcbd7cd74afeeacae459531691fb589480d12cb06cd2480c')
        self.assertEqual([line.split()[1] for line in (HERE / 'cards.sha256').read_text().splitlines()],
                         [f'house{i}.txt' for i in range(1, 5)])
        for name, seed, start in [('agent', 729, 1), ('repeat', 1701, 3)]:
            order = list(range(134))
            random.Random(seed).shuffle(order)
            revised = set()
            for j in range(2):
                ids = [int(v) for v in (HERE / f'batch{start+j}.txt').read_text().split(',')]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(67*j < v <= 67*(j+1) for v in ids))
                revised.update(order[v-1] for v in ids)
            self.assertEqual([2 if i in revised else 50 for i in range(134)],
                             [int(r[name]) for r in self.rows])
        self.assertEqual(sum(r['agent'] == r['repeat'] for r in self.rows), 129)

    def test_replay(self):
        # Build a private copy so the test never overwrites released outputs.
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp) / 'alf'
            tmp.mkdir()
            shutil.copyfile(HERE.parent / 'prefix.py', tmp.parent / 'prefix.py')
            for filename in ['seen.npz', 'unseen.npz', 'worker.py', 'collect.py',
                             'analyze_alf.py', 'secondary.py', *[f'batch{i}.txt' for i in range(1, 5)]]:
                shutil.copyfile(HERE / filename, tmp / filename)
            for script in ['analyze_alf.py', 'secondary.py']:
                subprocess.run([sys.executable, script], cwd=tmp, check=True, stdout=subprocess.PIPE)
            for filename in ['results.json', 'secondary.json']:
                self.assertEqual(json.loads((tmp / filename).read_text()),
                                 json.loads((HERE / filename).read_text()))
            self.assertEqual((tmp / 'choices.csv').read_text(), (HERE / 'choices.csv').read_text())


if __name__ == '__main__':
    unittest.main()
