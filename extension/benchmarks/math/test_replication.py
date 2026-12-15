import gzip
import json
import unittest
import numpy as np
from replicate import ROOT, TASKS, digest, take
from run_math import verify


class TestReplication(unittest.TestCase):
    def test_hashes(self):
        for manifest in ['frozen.json','sealed_hash.json']:
            for n,h in json.loads((ROOT/manifest).read_text()).items():
                self.assertEqual(digest(n),h)

    def test_replication(self):
        decisions = json.loads(gzip.decompress((ROOT/'sealed.json.gz').read_bytes()))
        for k,task in enumerate(TASKS):
            rows = json.loads(gzip.decompress((ROOT/(task+'_new.json.gz')).read_bytes()))
            stats = json.loads((ROOT/(task+'_new.json')).read_text())
            self.assertEqual(decisions[task],[[r['seed'],r['choices']['reactive'],r['choices']['learned']] for r in rows])
            self.assertEqual([r['seed'] for r in rows],[28000000+10000*k+i for i in range(2048)])
            y = np.array([[verify(task,s) for s in r['solutions']] for r in rows])
            np.testing.assert_array_equal(y.mean(0),stats['clocks'])
            for name,entry in stats['test'].items():
                c = np.array([r['choices'][name] for r in rows])
                v = take(y,c)
                self.assertEqual(v.mean(),entry['mean'])
                self.assertEqual(v.mean()-y[:,2+k].mean(),entry['gain'])
                self.assertEqual(entry['matching']+entry['mix'],entry['gain'])


if __name__ == '__main__':
    unittest.main()
