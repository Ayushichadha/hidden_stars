"""Render figures for autonomous research from the archived studies."""
from pathlib import Path
import csv
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'live'))
import lab

ink, teal, rust, grey = '#123349', '#006D66', '#A3421C', '#587083'
plt.rcParams.update({'font.size':9,'axes.titleweight':'bold','axes.titlecolor':ink,
 'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})


def loop():
    fig, ax = plt.subplots(figsize=(7,2.75))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,700),ylim=(275,0))
    ax.axis('off')
    def arrow(a,b,c=ink):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=c,lw=1.25,
            shrinkA=0,shrinkB=1))
    def box(x,y,w,c,label,body):
        ax.add_patch(FancyBboxPatch((x,y),w,69,boxstyle='round,pad=0,rounding_size=6',
                                    edgecolor=c,facecolor=c+'0D',linewidth=1))
        ax.text(x+w/2,y+19,label,ha='center',va='center',weight='bold',color=c,fontsize=10.1)
        ax.text(x+w/2,y+46,body,ha='center',va='center',color=ink,fontsize=9)
    ax.text(5,18,'DEVELOPMENT',color=teal,weight='bold')
    ax.text(520,18,'TWO OUTCOMES',color=rust,weight='bold')
    ax.plot([506,506],[4,270],ls='--',color=grey,lw=.8)
    box(5,35,143,ink,'Propose','Select a program\nor edit an earlier one')
    box(175,35,142,teal,'Assign cases','Reuse a batch or\ndraw fresh cases')
    box(344,35,145,ink,'Run the worker','Score outcomes\nand charge the budget')
    box(344,182,145,teal,'Recommend','Freeze one program\nwhen trials run out')
    box(520,182,175,rust,'Deploy','Run on unseen cases\nMeasure mean quality')
    box(5,182,172,ink,'Update memory','Retain programs, gains\nand remaining budget')
    arrow((148,69),(175,69))
    arrow((317,69),(344,69))
    ax.plot([416,416,91],[104,142,142],color=ink,lw=1.25)
    arrow((91,142),(91,182))
    ax.plot([5,1,1],[216,216,125],color=teal,lw=1.25)
    ax.plot([1,62],[125,125],color=teal,lw=1.25)
    arrow((62,125),(62,104),teal)
    ax.text(13,164,'Repeat',color=teal,weight='bold')
    arrow((177,217),(344,217),teal)
    ax.text(260,205,'Budget exhausted',color=teal,ha='center')
    arrow((489,217),(520,217),rust)
    ax.text(606,62,'Best observed trial',color=ink,weight='bold',ha='center',fontsize=10)
    ax.text(606,94,'How large was the\nbiggest gain in search?',ha='center')
    ax.text(606,149,'Selected program',color=rust,weight='bold',ha='center',fontsize=10)
    fig.savefig(HERE/'loop.pdf')


def outcomes():
    nav=json.loads((BASE/'transfer/raw/summary.json').read_text())['methods']
    records=list(csv.DictReader((BASE/'live/results.csv').open()))[:48]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.4,2.95),layout='constrained')
    a.set_title('A    Navigation',loc='left')
    keys=['uniform/shared','uniform/separate','halving/shared','halving/separate']
    for i,k in enumerate(keys):
        dev,test=100*nav[k]['apparent'],100*nav[k]['test']
        a.plot([test,dev],[3-i]*2,color=grey,alpha=.72)
        a.scatter(dev,3-i,s=34,fc='white',ec=ink,zorder=3)
        a.scatter(test,3-i,s=34,color=teal if i%2==0 else rust,zorder=4)
    a.set(xlabel='Mission success (%)',yticks=[3,2,1,0],ylim=(-.5,3.6),xlim=(63,84),
          yticklabels=['Uniform, paired','Uniform, fresh','Race, paired','Race, fresh'])
    a.text(66,3.42,'Test',fontsize=8,ha='center')
    a.text(76,3.42,'Development',fontsize=8,ha='center')
    b.set_title('B    Live program design',loc='left')
    b.axvline(0,ls='--',lw=1,color=grey)
    for k,title in enumerate(['Prepared','Random']):
        gaps=[]
        for m in range(12):
            pair=records[4*m+2*(1-k):4*m+2*(1-k)+2]
            gaps.append(sum(float(r['test'])*(1 if r['shared']=='True' else -1) for r in pair))
        b.scatter(gaps,np.linspace(k-.20,k+.20,12),color=grey,alpha=.6,s=16,lw=0)
        b.scatter(np.mean(gaps),k,marker='D',s=54,edgecolor='white',color=teal,zorder=4)
    b.set(yticks=[0,1],yticklabels=['Prepared','Random'],ylim=(-.55,1.55),
          xlabel='Paired minus fresh radius sum')
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.15)
        ax.tick_params(axis='y',length=0)
    fig.savefig(HERE/'outcomes.pdf')


def example():
    job=lab.design()['R02']
    rows=json.loads((BASE/'live/sessions/R02.json').read_text())['trials']
    rec=list(csv.DictReader((BASE/'live/results.csv').open()))[1]
    p=rec['selected']
    start, end, x=lab.run(p,job,phase=2,n=256)
    y=np.random.default_rng(lab.seed(job,0,2)).uniform(.04,.96,(256,12,2))
    fig,axs=plt.subplots(1,3,figsize=(7.4,2.65),width_ratios=[1,1,1.2],layout='constrained')
    for ax,centers,title,total,c in zip(axs[:2],[y[0],x[0]],['Initial layout',p],
                                          [start[0],end[0]],[grey,teal]):
        for i,q in enumerate(centers):
            r=min(*q,*(1-q),min(np.linalg.norm(v-q)/2 for j,v in enumerate(centers) if j!=i))*(1-1e-12)
            ax.add_patch(Circle(q,r,fc=c+'20',ec=c,lw=1))
            ax.scatter(*q,color=c,s=2)
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xticks=[],yticks=[],xlabel=f'Sum of radii   {total:.4f}')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(grey)
        ax.set_title(title)
    ax=axs[2]
    test=json.loads(rec['test_by_program'])
    ax.plot(range(1,7),np.array(test)-float(rec['initial']),'o-',ms=4,label='Test',color=teal)
    ax.plot(range(1,7),[r['gain'] for r in rows],'o-',ms=4,label='Development',color=rust)
    ax.set(xticks=range(1,7),xlabel='Trial number')
    ax.set_title('Mean gain by trial')
    ax.set_ylim(.247,.274)
    ax.legend(fontsize=7,ncol=2,frameon=False,loc='upper center',columnspacing=.7)
    fig.savefig(HERE/'example.pdf')


if __name__=='__main__':
    loop()
    outcomes()
    example()
