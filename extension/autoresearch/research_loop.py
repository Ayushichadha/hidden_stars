"""Adapt a tiny policy program on development tapes. One edit per experiment."""
import json,random
import numpy as np
from controllers import features

# Each program has one instruction per stage. W or F are unconditional.
# Otherwise F if a specified prefix statistic exceeds the threshold, W if not.
BANK=['W','F','start>0','score>0','score>1','score>2','score>3','score>4',
      'gain>0.25','gain>0.5','gain>1','gain>2','hits<1','hits<2','hits<3','hits<4',
      'last>0.05','last>0.25','last>0.5','spread<0.1','spread<0.5','spread<1']
def signals(d,loc,sd):
    u=d['u']
    features_by_node=[]
    for h in range(1,16):
        x=features(d,h)
        stats={'start':(x[:,0]-loc)/sd,'score':(x[:,1]-loc)/sd,'gain':x[:,2]/sd,
               'hits':x[:,-2] if h>1 else np.zeros(len(x)),
               'last':x[:,-3]/sd if h>1 else np.zeros(len(x)),
               'spread':x[:,-1]/sd if h>1 else np.zeros(len(x))}
        b=[np.zeros(len(x)),np.ones(len(x))]
        for rule in BANK[2:]:
            op='>' if '>' in rule else '<'
            f,v=rule.split(op)
            b.append(stats[f]>float(v) if op=='>' else stats[f]<float(v))
        features_by_node.append(np.stack(b))
    return np.stack(features_by_node).astype(int)

def choose(bank,prog,log=False):
    idx=np.arange(bank.shape[-1])
    h=np.ones(len(idx),int)
    for gene in prog:
        h=2*h+bank[h-1,gene,idx]
    return h-16

def search(i,train,use_memory,regime):
    # No validation/test observations used to evolve or select the program.
    u=train['u']
    loc,sd=u[:,1].mean(),u[:,1].std()
    bank=signals(train,loc,sd)
    gen=random.Random(799+i)
    seen=set()
    best=(0,0,0,0)
    best_score=u[:,16].mean()
    logs=[]
    for step in range(80):
        parent=best
        for retry in range(500):
            pos=gen.randrange(4)
            # At step zero only initial score and constant instructions apply.
            edit=gen.randrange(3 if pos==0 else len(BANK))
            gene=parent[:pos]+(edit,)+parent[pos+1:]
            if edit==parent[pos] or (use_memory and gene in seen):continue
            break
        else:
            # One-edit neighborhood exhausted. Try a different pair of edits.
            gene=(gen.randrange(3),)+tuple(gen.randrange(len(BANK)) for _ in range(3))
        calls=choose(bank,gene)
        value=float(u[np.arange(len(u)),16+calls].mean())
        keep=value>best_score+1e-13
        logs.append(dict(i=i,regime=regime,memory=use_memory,step=step,
                         parent=[BANK[j] for j in parent],trial=[BANK[j] for j in gene],
                         mean=value,delta_from_parent=value-best_score,
                         repeated=gene in seen,decision='retain' if keep else 'reject'))
        seen.add(gene)
        if keep:best,best_score=gene,value
    return (best,loc,sd),logs

def deploy(d,fit):
    prog,loc,sd=fit
    return choose(signals(d,loc,sd),prog),[BANK[g] for g in prog]
