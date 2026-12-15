"""Render the paper's information flow and the executed cap-set policy."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
ink = '#123349'
teal = '#006D66'
rust = '#A3421C'
slate = '#3D5669'
fig, ax = plt.subplots(figsize=(6.6, 4.45))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0, 660), ylim=(445,0))
ax.axis('off')


def text(x,y,s,size=11,color=ink,bold=False,ha='center'):
    ax.text(x,y,s,ha=ha,va='center',color=color,fontsize=size,
            weight='bold' if bold else 'normal',linespacing=1.18)


def box(x,y,w,h,title,line='',color=ink,fill='#F0F4F7'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=7',
                                ec=color,lw=.85,fc=fill))
    text(x+w/2,y+h/2-(12 if line else 0),title,11,color,True)
    if line:
        text(x+w/2,y+h/2+12,line,10,slate)


def arrow(pts,color=ink):
    x,y=zip(*pts[:-1])
    ax.plot(x,y,lw=1.15,color=color)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=11,
                                 color=color,lw=1.15,shrinkA=0,shrinkB=1))


text(8,18,'A    Fit on matched starts',13,ink,True,'left')
box(8,45,175,66,'Frozen worker','Same random tape')
box(224,45,206,66,'All switch times','Signals and outcomes')
box(471,45,181,66,'Backward pass','Fit at price c',teal,'#E3F3F0')
arrow([(183,78),(224,78)])
arrow([(430,78),(471,78)])
ax.plot([8,340],[140,140],color='#ABBEC7',lw=.8)
text(8,166,'B    Deploy on a new start',13,ink,True,'left')
box(8,195,173,66,'Worker','Broad search')
box(236,195,185,66,'Supervisor','Time and history',teal,'#E3F3F0')
box(477,195,175,66,'Switch once','Local repair',rust,'#FFF1E8')
arrow([(561,111),(561,157),(379,157),(379,195)],teal)
text(475,128,'Policy',10,teal,True)
arrow([(181,228),(236,228)],teal)
arrow([(421,228),(477,228)],rust)
arrow([(314,261),(314,301),(94,301),(94,261)],slate)
text(205,317,'Wait one window',10.5,slate)
# A read reveals the current symbol to the supervisor, never to the terminal action.
arrow([(397,261),(397,301),(442,301),(442,249),(421,249)],teal)
text(451,295,'Buy a reading',10,teal,True,'left')
text(451,314,'then decide',10,teal,False,'left')
ax.plot([8,652],[348,348],color='#ABBEC7',lw=.8)
text(8,370,'C    Example path at 0.01 vertex per reading',12,ink,True,'left')
for x,t,y,c in [(65,'Start','Below 37',slate),(230,'4 proposals','Skip',slate),
                (395,'8 proposals','Still below 37',teal),(570,'12 proposals','Reach 37 → repair',rust)]:
    text(x,400,t,10,c,True)
    text(x,423,y,10,c)
for x in [125,290,460]:
    arrow([(x,413),(x+30,413)],slate)
fig.savefig(out/'architecture.pdf')
