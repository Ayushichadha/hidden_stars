"""Count real decisions in the confirmation cohort and plot their consequences."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
d=json.loads((HERE.parent/'confirmation/results.json').read_text())
data=np.load(HERE.parent/'confirmation/paths.npz')
scores=data['terminal']
s=data['initial_score']
policies=['0.01','0.03']
t0=np.asarray(d['clocks'])[s-min(d['support'])]
y0=scores[np.arange(len(s)),t0]
ink,teal,rust='#123349','#006d66','#a3421c'
plt.rcParams.update({'font.size':9,'axes.titleweight':'bold','axes.titlecolor':ink,
 'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.85),layout='constrained')
a.set_title('A    When the policy switches',loc='left')
b.set_title('B    Where the net gain comes from',loc='left')
for k,(p,c) in enumerate(zip(policies,[teal,rust])):
    t=data['t'+p]
    q=data['q'+p]
    cnt=np.bincount(t,minlength=6)
    assert cnt.tolist()==d[p]['counts']
    net=scores[np.arange(len(s)),t]-float(p)*q-y0
    g=np.array([net[s==v].sum()/len(s) for v in d['support']])
    np.testing.assert_allclose(g.sum(),d[p]['gains'][0])
    print(p,cnt,g)
    a.bar(np.arange(6)+(k-.5)*.39,cnt/len(s)*100,width=.37,color=c,label='Price '+p)
    b.bar(np.array(d['support'])+(k-.5)*.39,1000*g,width=.37,color=c)
a.set(xticks=range(6),xticklabels=['0','4','8','12','16','Never'],xlabel='Broad proposals before repair',ylabel='Starts (%)',ylim=(0,72))
a.legend(frameon=False,fontsize=8,loc='upper right')
b.set(xticks=d['support'],xlabel='Initial vertex count',ylabel='Net vertices per 1,000 starts')
b.axhline(0,color=ink,linewidth=.8)
for ax in [a,b]:
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
fig.savefig(HERE/'decisions.pdf')
