"""Reprice the same actions. The one-read upper envelope may choose a new rule."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
d = json.loads((root/'data/results.json').read_text())
p, n = d['policies'], d['n']
c = np.linspace(0, .055, 551)
base = p['initial']['total']
navy, teal, rust, slate = '#153854', '#00746D', '#AE4A22', '#647586'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':navy,'text.color':navy})
fig, (a,b) = plt.subplots(1,2, figsize=(8.2,3.6), gridspec_kw={'width_ratios':[1.3,1]})
fig.subplots_adjust(left=.087, bottom=.20, right=.98,top=.83,wspace=.35)
a.set_title('A   Value at different reading prices',loc='left',fontsize=10,weight='bold',pad=12)
a.axhline(0, color=slate, lw=1)
a.axvline(.025, color=slate, lw=1, ls=':')
for name,col,label in [('repeated',rust,'Repeated threshold'),('frozen',navy,'Frozen policy')]:
    r = p[name]
    a.plot(c,1000*(r['total']-base-c*r['reads'])/n, color=col, lw=2, label=label)
best = sum(np.maximum(s['fixed_total'], s['read_total']-c*s['count']) for s in d['sizes'].values())
a.plot(c,1000*(best-base)/n,color=teal,lw=1.9,ls='--',label='Best with one reading')
a.set(xlim=(0,.055),ylim=(-39,57),xticks=[0,.01,.025,.04,.055],xlabel='Charge per reading (vertices)',
      ylabel='Net gain per 1,000 starts')
a.legend(frameon=False, fontsize=8, loc='lower left',handlelength=1.5)
b.set_title('B   Additional readings at 0.025',loc='left',fontsize=10,weight='bold',pad=12)
values=[(p['frozen']['total']-p['one_bit']['total'])*1000/n,
        -.025*(p['frozen']['reads']-p['one_bit']['reads'])*1000/n]
values.append(sum(values))
b.bar([0,1,2],values,width=.61,color=[teal,rust,navy])
b.axhline(0, lw=.7, color=slate)
for j, v in enumerate(values):
    b.text(j,v+(.32 if v>0 else -.32),f'{v:+.3f}',ha='center',va='bottom' if v>0 else 'top',weight='bold')
b.set(ylim=(-6.9,6.9),ylabel='Vertices per 1,000 starts',xticks=[0,1,2],xticklabels=['Gross gain','Charge','Net gain'])
b.set_xlabel('Effect of the second inspection')
for ax in (a,b):
    ax.tick_params(length=3,color=slate,labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(slate)
fig.savefig(root/'joint.pdf',metadata={'CreationDate':None})
