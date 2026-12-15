import json
from pathlib import Path
import unittest

import numpy as np
from replicate import SAMPLES, evaluate


class FreshTests(unittest.TestCase):
    def test_joint_counts(self):
        obj=json.loads(Path(__file__).with_name('replication.json').read_text())
        for size,_,count in SAMPLES:
            item=obj[str(size)]
            self.assertEqual(item['n'],count)
            self.assertTrue(all(k>=0 for k in item['counts']))
            self.assertEqual(item,evaluate(item['counts']))
            # A success in the first 84 implies a never success. A success
            # in the first 12 of the second path also solves the early branch.
            self.assertEqual(item['counts'][2]+item['counts'][10],0)

    def test_paired_estimand(self):
        h=np.arange(16)
        r=evaluate(h)
        for name,offset in [('late',2),('never',1)]:
            baseline=[bool(i&offset) for i in range(16) for _ in range(h[i])]
            policy=[bool(i&(4 if i>=8 else offset)) for i in range(16) for _ in range(h[i])]
            self.assertEqual(r[name]['baseline'],sum(baseline))
            self.assertEqual(r[name]['policy'],sum(policy))
            self.assertEqual(r[name]['rescues'],sum(p and not b for p,b in zip(policy,baseline)))
            self.assertEqual(r[name]['losses'],sum(b and not p for p,b in zip(policy,baseline)))

    def test_primary(self):
        item=json.loads(Path(__file__).with_name('replication.json').read_text())['16']
        self.assertEqual(item['activated'],18316)
        for tag,delta in [('late',384),('never',-1046)]:
            self.assertEqual(item[tag]['policy']-item[tag]['baseline'],delta)
            self.assertLess(item[tag]['paired_p'],.025)

    def test_partitions(self):
        intervals=[(10000,22000),(30000,34000),(100000,120000),(500000,500100),(600000,700000)]
        intervals+= [(first,first+count) for _,first,count in SAMPLES]
        self.assertTrue(all(b<=c for (_,b),(c,_) in zip(intervals,intervals[1:])))
