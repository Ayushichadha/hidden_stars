from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,
                     'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12,
                     'xtick.major.size':0,'ytick.major.size':0,'text.color':'#182e44'})
blue,teal,orange='#213F61','#087770','#bf502e'
def layout(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dae3ea',lw=.6)
def finish(fig,name):
    fig.tight_layout(pad=.5,w_pad=2)
    fig.savefig('paper/'+name+'.pdf',bbox_inches='tight')
fig,ax=plt.subplots(figsize=(7,1.65))
for i,k in enumerate([2,5]):
    for t in range(1,9):
        color='#dce4eb' if t==1 else blue if t<=k else teal
        ax.barh(1-i,.96,left=t-.98,color=color,height=.53)
        ax.text(t-.5,1-i,str(t),ha='center',va='center',color='white' if t!=1 else blue)
    ax.text(-.16,1-i,'[1, %s]'%k,va='center',ha='right',weight='bold')
    ax.annotate('replace',xy=(k,1.27-i),xytext=(k,1.52-i),ha='center',color=orange,arrowprops=dict(arrowstyle='-',color=orange))
ax.set(xlim=(-.9,8.1),ylim=(-.4,1.8))
ax.axis('off')
finish(fig,'timing')
s=json.load(open('scout/summary.json'))
x=pd.read_csv('../experiments/schedule_sweep_k2/per_episode_matrix.csv').groupby('schedule_k').sum(numeric_only=True)
fig,aa=plt.subplots(1,2,figsize=(7.1,2.6))
a,b=aa
for ax in aa:layout(ax)
a.plot(x.index,100*x.tokens_correct/x.tokens_valid,'o-',color=blue)
a.axhline(s['oracle']['micro_pct'],ls='--',color=teal)
a.text(2,52.3,'Outcome oracle',color=teal)
a.set(ylim=(50.8,52.55),xlabel='Replacement after pass',title='A   Micro accuracy (%)')
vals=s['trees']['net_tokens_by_id110']
b.bar(np.arange(len(vals)),vals,color=[orange if v>200 else blue for v in vals])
b.axhline(0,color=blue,lw=.6)
b.set(title='B   Tree policy vs. clock (tokens)',xlabel='Block of 110 consecutive IDs',ylim=(-100,475))
for i,v in enumerate(vals):
    if v>200:b.text(i,v+12,'+'+str(v),ha='center',color=orange)
finish(fig,'scout')
q=json.load(open('queens/followup.json'))
fig,ax=plt.subplots(figsize=(7,2.35))
for i,(label,key) in enumerate([('Reactive vs. late','reactive'),('Optional vs. never','optional'),('Agent rule vs. late','verbal'),('Never vs. late','never')]):
    r=q[key]; m=r['gain']*100;lo,hi=np.array(r['ci'])*100
    ax.plot([lo,hi],[3-i]*2,color=blue,lw=2)
    ax.scatter(m,3-i,color=teal if m>0 else orange,s=28,zorder=4)
    ax.text(hi+.13,3-i,f'{m:+.3f}',va='center')
ax.set(yticks=range(4),yticklabels=['Never vs. late','Agent rule vs. late','Optional vs. never','Reactive vs. late'],xlim=(-2,7.2),ylim=(-.5,3.55),xlabel='Change in solve rate (percentage points)')
ax.axvline(0,color=blue,lw=.8,ls='--')
finish(fig,'contrast')

rep=json.load(open('queens/replication.json'))
fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.58),gridspec_kw={'width_ratios':[1,1.1]})
s=rep['16']
lo=s['never']['gain_pp']
hi=s['late']['gain_pp']
boundary=-lo/(hi-lo)
layout(a)
a.axhline(0,color=blue,lw=.7)
a.plot([0,1],[lo,hi],color=blue,lw=2)
a.scatter([0,1],[lo,hi],c=[orange,teal],zorder=4)
a.axvline(boundary,color=blue,lw=.8,ls='--')
a.text(boundary-.03,-.16,f'{boundary:.1%}',color=blue,ha='right')
a.set(xlim=(-.04,1.04),ylim=(-.24,.12),xticks=[0,.25,.50,.75,1],
      xlabel='Probability of a late restart',title='A   Changing the fallback',ylabel='Gain (percentage points)')
sizes=[12,16,20,24]
for offset,key,color,marker in [(-.11,'late',teal,'o'),(.11,'never',orange,'s')]:
    rows=[rep[str(k)][key] for k in sizes]
    m=np.array([r['gain_pp'] for r in rows])
    err=np.abs(np.array([r['ci_pp'] for r in rows]).T-m)
    b.errorbar(m,np.arange(4)+offset,xerr=err,fmt=marker,color=color,ms=4,capsize=2,label=key.capitalize())
b.axvline(0,color=blue,lw=.7)
b.set(yticks=np.arange(4),yticklabels=[str(v)+' queens' for v in sizes],ylim=(3.5,-.5),
      xlim=(-5,.55),xlabel='Gain (percentage points)',title='B   Changing the board size')
b.legend(loc='upper left',frameon=False,fontsize=8)
finish(fig,'replication')
