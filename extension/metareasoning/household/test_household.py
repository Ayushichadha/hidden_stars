import unittest
import json
from replay import ROOT,splits,frontier,fit,UNIT,COSTS,HORIZONS,run
import numpy as np

class Household(unittest.TestCase):
    def test_split(self):
        d=splits()
        self.assertEqual([len(v[0]) for v in d.values()],[97,43,134])
        layouts=[set(v[2]) for v in d.values()]
        self.assertEqual(len(layouts[-1]),4)
        self.assertEqual(sum(map(len,layouts)),len(set.union(*layouts)))
    def test_optima(self):
        for z,tm,_,_ in splits().values():
            for b in HORIZONS:
                y=(tm<=b).astype(int)
                lines=frontier(z,y)
                self.assertEqual(lines[-1][2]*UNIT,fit(z,y,0,'initial')[0])
                for c in COSTS:
                    self.assertEqual(max(r*UNIT-c*q for _,q,r in lines),fit(z,y,c)[0])
    def test_replay(self):
        results,rows=run()
        self.assertEqual(len(rows),2740)
        self.assertEqual(json.loads(json.dumps(results)),json.loads((ROOT/'results.json').read_text()))
        self.assertEqual(len(results['tie_audit']['tied_initial']),20)
        self.assertEqual(results['test']['diagnostics']['12']['break_even'],'1/64')
        self.assertTrue(all(t==m==q==0 for _,_,_,_,t,m,q,_,_ in rows))
