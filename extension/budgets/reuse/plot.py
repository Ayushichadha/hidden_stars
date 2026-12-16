"""Plot the reported search and deployment metrics on their own axes."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
d = Path(__file__).resolve().parent
r = json.loads((d/'summary.json').read_text())['means']
names = ['PPP','adaptive','PPF','PFP','FPP','PFF','FFP','FPF','FFF']
colors = ['#007868','#B0471C']+['#365670']*7
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,'text.color':'#173754'})
fig,axes=plt.subplots(1,2,figsize=(7.4,3.12),sharey=True)
fig.subplots_adjust(left=.12,bottom=.17,right=.94,top=.83,wspace=.24)
for ax,key,title in zip(axes,['normalized','best'],['A   Recommended program','B   Largest observed trial']):
    x = [r[n][key] for n in names]
    ax.set_title(title,loc='left',fontweight='bold',fontsize=10,pad=10)
    ax.set_xlim((.430,.479) if key=='normalized' else (1,1.33))
    for j,v in enumerate(x):
        ax.hlines(-j,ax.get_xlim()[0],v,lw=1,color='#CBD7DC')
        ax.scatter(v,-j,s=22,color=colors[j])
        ax.annotate(f'{v:.4f}',(v,-j),xytext=(5,-2.7),textcoords='offset points',fontsize=8)
    ax.tick_params(axis='y',length=0)
    ax.set_yticks(-np.arange(len(names)),['Adaptive' if n=='adaptive' else n for n in names])
    ax.tick_params(axis='x',labelsize=8)
fig.savefig(d/'reuse.pdf',metadata={'CreationDate':None})
