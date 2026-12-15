"""Build manuscript figures from the bundled results (run from benchmarks)."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

def read(name):
    return json.loads(Path(name+'.json').read_text())

plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#9CAAB4','text.color':'#183449',
                     'xtick.color':'#183449','ytick.color':'#183449',
                     'axes.labelcolor':'#183449','axes.axisbelow':True})
out=Path('paper')
out.mkdir(exist_ok=True)
navy,teal,orange='#183449','#087E79','#B84715'
s=read('search_bounds')
b=read('bounds')['fresh']['rates']
fig,ax=plt.subplots(figsize=(3.55,2.22))
labels=['BabyAI','Cap set','7-cycle','2D ratio','3D ratio','Triangle']
rows=[dict(b,clock=b['constant'])]+list(s.values())
for i,r in enumerate(rows):
    gap=r['oracle']-r['clock']
    end=100*(r['prefix']-r['clock'])/gap
    first=100*(r['initial']-r['clock'])/gap
    ax.barh(-i,max(end,0),height=.52,color=teal)
    ax.barh(-i,max(first,0),height=.52,color=navy)
    ax.text(end+.32,-i,f'{max(0,end):.1f}%',va='center',fontsize=8)
ax.set_yticks(-np.arange(6),labels)
ax.set_xticks([0,5,10,15,20])
ax.tick_params(length=0)
ax.grid(axis='x',lw=.5,color='#CDD9DE')
ax.set_xlim(0,21)
ax.set_xlabel('Share of the oracle gap (%)')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=navy,label='Initial signal'),Patch(color=teal,label='Later signals')],ncol=2,loc='lower center',bbox_to_anchor=(.46,.98),frameon=False,fontsize=8)
fig.savefig(out/'observable.png',bbox_inches='tight',pad_inches=.03,dpi=500)
plt.close(fig)

c=read('confirmation')
fig,ax=plt.subplots(figsize=(3.42,1.79))
for i,(k,label) in enumerate([('prefix','Prefix rule'),('raw','Unpruned'),('trees','Trees'),('reactive','Reactive'),('fitclock','Fit clock')]):
    r=c[k]
    lo,hi=np.array(r['ci'])*100
    ax.hlines(-i,lo,hi,color=teal,lw=2.1)
    ax.scatter(np.array(r['fits'])*100,[-i+.19]*5,s=10,c=orange,zorder=4,linewidths=.3,edgecolors='white')
    ax.scatter(r['gain']*100,-i,color=navy,s=22,zorder=4)
ax.axvline(0,ls='--',lw=.85,color='#5F6C76')
ax.set_yticks(-np.arange(5),['Prefix rule','Unpruned','Trees','Reactive','Fit clock'])
ax.set_xticks([-.8,-.4,0,.4,.8])
ax.tick_params(length=0)
ax.set_ylim(-4.4,.64)
ax.set_xlabel('Gain over tuning clock (points)')
ax.set_xlim(-.86,.86)
fig.savefig(out/'fits.png',bbox_inches='tight',pad_inches=.03,dpi=500)
