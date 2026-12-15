from pathlib import Path
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
file=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'theory/frontier.json'
data=json.loads(file.read_text())
fig,axes=plt.subplots(1,2,figsize=(7.0,2.45))
for ax,key,label,scale,xmax in zip(axes,['cap','baby'],['Cap sets','BabyAI'],[1,100],[.06,1.6]):
    for group,color,style,text in [('heldout','#ac501f','-','Evaluation optimum'),('train','#145779','--','Training optimum')]:
        a=data[key+'_'+group]['segments']
        x=np.linspace(0,xmax,500)
        y=np.max([scale*(v['mean_reward']-a[-1]['mean_reward'])-x*v['mean_reads'] for v in a],axis=0)
        ax.plot(x,y,style,label=text,color=color,lw=1.9)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(label,weight='bold',fontsize=10)
    ax.set_xlim(0,xmax);ax.grid(axis='y',alpha=.19)
    ax.set_xlabel('Price per read ('+('vertices' if scale==1 else 'percentage points')+')')
    ax.set_ylabel('Net gain ('+('vertices' if scale==1 else 'points')+')')
    ax.set_xticks([0,.02,.04,.06] if scale==1 else [0,.4,.8,1.2,1.6])
    ax.set_ylim(bottom=-.002 if scale==1 else -.013)
axes[1].legend(frameon=False,fontsize=8,loc='upper right')
fig.tight_layout(pad=.55,w_pad=1.3)
fig.savefig(Path(__file__).parent/'price.png',dpi=350)
