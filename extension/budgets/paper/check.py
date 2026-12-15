"""Verify manuscript tables against archived results and diagnostic scripts."""
from pathlib import Path
import re
import json
import sys

import numpy as np
import tables

sys.path.insert(0,str(tables.BASE/'allocation'))
import menus

paper = (tables.HERE/'budgets.tex').read_text()
count = 0


def compare(fragment, cols, values):
    global count
    lines = paper.split(fragment,1)[1].split(r'\midrule',1)[1].split(r'\bottomrule',1)[0]
    lines = [r for r in lines.splitlines() if '&' in r][:len(values)]
    for line, row in zip(lines, values, strict=True):
        printed = line.replace(r'\\','').split('&')[-cols:]
        for v, token in zip(row,printed,strict=True):
            token = token.strip()
            assert abs(float(token)-v) <= .5*10**(-len(token.split('.')[1])) + 1e-11, (line,v)
            count += 1


math = {r['policy']:float(r['test']) for r in tables.rows('allocation/summary.csv')}
compare('Mean normalized gain of the exported program', 2,
        [[math[a+'_'+p] for a in ('paired','independent')]
         for p in ['race','fixed8','sweep','fixed4','greedy','ucb']])
nav = json.loads((tables.BASE/'transfer/raw/summary.json').read_text())['methods']
compare('BabyAI success rates',2,
        [[nav[m+'/'+d][k]*100 for k in ['apparent','test']]
         for m in ['uniform','halving'] for d in ['shared','separate']])
live = json.loads((tables.BASE/'live/summary.json').read_text())
compare('Final sum of radii on the live',2,
        [[live[m][k][d] for d in ['common','fresh']]
         for m,k in [('agent','first_trial'),('agent','final_trial'),('agent','test'),
                     ('agent','list_best'),('sweep','test'),('random','test')]])
edit = json.loads((tables.BASE/'edit/summary.json').read_text())['scores']
compare('Mean test radius sum over',4,
        [[edit[m+'_'+d] for d in ['common','fresh','confirm','pooled']]
         for m in ['incumbent','last','random']])
for k,v in menus.report().items():
    np.testing.assert_allclose(v,json.loads((tables.BASE/'allocation/menus.json').read_text())[k])
print(f'Checked {count} comparison cells and all four-program menu diagnostics.')
