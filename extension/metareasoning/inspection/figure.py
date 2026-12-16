"""Generate manuscript inputs entirely from grouped outcomes and online logs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parent
result = json.loads((D/'results.json').read_text())
follow = json.loads((D/'retest.json').read_text())
primary = result['primary']['pooled']
records = list(csv.DictReader((D/'timing.csv').open()))
cpu = {k:np.array([int(r['cpu_ns'])/int(r['n']) for r in records if r['method']==k])
       for k in primary if k!='retrospective'}
rows = []
for k,name in zip(cpu,['Common clock','Initial confidence','One reading','Repeated','Fitted calendar','Adaptive']):
    p = primary[k]
    rows.append(f"{name} & {100*p['correct']:.3f} & {p['extra_rounds']+1:.3f} & {p['reads']:.3f} & {p['net']:.6f} & {np.median(cpu[k]):.1f}"+r'\\')
(D/'values.tex').write_text('\n'.join(rows)+'\n')
a = (cpu['adaptive']-cpu['calendar']).reshape(3,32)
b = np.take_along_axis(a[None,:,:],np.random.default_rng(778).integers(32,size=(20000,3,32)),axis=2)
print('Paired CPU median, interval',np.median(a),np.quantile(np.median(b,axis=(1,2)),[.025,.975]))
navy,green,rust,gray = '#173754','#007868','#B0471C','#657991'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.labelcolor':navy,'text.color':navy,'axes.edgecolor':gray})
fig,(ax,bx)=plt.subplots(1,2,figsize=(8.6,3.58))
fig.subplots_adjust(left=.08,right=.98,wspace=.37,top=.8,bottom=.2)
ax.set_title('A   Performance after inspection charges',loc='left',fontweight='bold',fontsize=10,pad=15)
for k,label,offset in [('adaptive','Adaptive',(-5,9)),('calendar','Calendar',(9,-15)),('repeated','Repeated',(-4,8)),('single','One reading',(-14,7)),('initial','Initial',(0,10)),('clock','Clock',(0,-14))]:
    p=primary[k]
    u,v=np.median(cpu[k]),p['net']
    col=green if k=='adaptive' else navy
    ax.scatter(u,v,color=col,s=28)
    ax.annotate(label,(u,v),xytext=offset,textcoords='offset points',ha='center',fontsize=8,color=col)
ax.set(xlim=(80,1120),ylim=(.592,.627),xlabel='Median process CPU per message (ns)',ylabel='Net utility')
bx.set_title('B   Sensitivity to channel noise',loc='left',fontweight='bold',fontsize=10,pad=15)
bx.axhline(0,color=gray,linewidth=.75)
for j,sample in enumerate([result['primary']['by_worker'],result['shift']['by_worker'],follow['rows']]):
    delta=np.array([r['retrospective']['gap'] for r in sample])*1000
    bx.scatter(j+np.arange(-1,2)*.11,delta,s=32,c=green if j!=1 else rust)
    bx.plot([j-.27,j+.27],[delta.mean()]*2,lw=1.1,c=navy)
    bx.text(j,delta.mean()+(.25 if j!=1 else -.5),f'{delta.mean():+.3f}',ha='center',weight='bold')
bx.set(xlim=(-.5,2.5),ylim=(-2.5,2.3),ylabel='Gain per 1,000 over best calendar',xticks=[0,1,2],
       xticklabels=['Original\n1.9','Shift\n2.2','Refit\n2.2'])
fig.savefig(D/'inspection.pdf',metadata={'CreationDate':None})
