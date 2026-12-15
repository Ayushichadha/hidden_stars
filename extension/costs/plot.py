"""Render both panels from the stored tables with Matplotlib."""
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
rows = list(csv.DictReader((HERE / 'matrix/cpu_endpoints.csv').open()))
summary = json.loads((HERE / 'live/summary.json').read_text())
agents = list(csv.DictReader((HERE / 'live/results.csv').open()))
ink, teal, rust = '#14364c', '#007369', '#b44b25'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': '#8497a2',
                     'xtick.color': ink, 'ytick.color': ink})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
a.set_title('A    Stopping at a certified score', loc='left', weight='bold')
for i, color in enumerate([teal, rust]):
    fixed = rows[i*9:(i+1)*9]
    a.plot([float(r['cpu_us'])/1000 for r in fixed], [float(r['score']) for r in fixed],
           'o-', color=color, ms=4, label=['All witnesses (W)', 'One witness (T)'][i])
    r = rows[18+i]
    x, y = float(r['cpu_us'])/1000, float(r['score'])
    a.scatter(x, y, color=color, marker='D', edgecolor='white', s=65, zorder=5)
    a.annotate(r['job'], (x, y), xytext=[(-24, 9), (15, -6)][i], textcoords='offset points',
               color=color, weight='bold')
a.set(xlabel='Mean process CPU (ms)', ylabel='Mean test score', ylim=(.59, 1.23))
a.grid(axis='y', alpha=.18)
a.legend(frameon=False, loc='lower right', fontsize=9)
b.set_title('B    Feedback during program design', loc='left', weight='bold')
b.axvline(0, color='#859aa5', ls='--', lw=1)
for y, name, color in [(2, 'disclosed', teal), (1, 'opaque', rust), (0, 'overall', ink)]:
    mean, lo, hi = summary['primary'] if y == 0 else summary[name]['effect']
    if y:
        subset = [r for r in agents if (r['known'] == 'True') == (y == 2)]
        v = [sum(float(r['score'])*(1 if r['feedback']=='True' else -1)
                 for r in subset if int(r['block']) == k) for k in range(10)]
        b.scatter(v, y+np.linspace(.1,.35,10), s=16, color=color, alpha=.55, linewidth=0)
    b.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], color=color, fmt='o', capsize=4, lw=2)
b.set(yticks=[0, 1, 2], yticklabels=['Overall', 'Opaque', 'Disclosed'],
      xlabel='Test score with feedback minus masked score', ylim=(-.5, 2.6))
b.tick_params(axis='y', length=0)
fig.savefig(HERE.parent / 'metareasoning/paper/costs.png', dpi=210)
