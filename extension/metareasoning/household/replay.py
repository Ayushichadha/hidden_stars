"""Retrospective sensing on 274 ALFWorld games. No simulator required."""
from pathlib import Path
import csv, json, random, sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parent
for d in ['baby','theory']:
    sys.path.insert(0,str(ROOT.parent/d))
from sensing import UNIT, COSTS, fit, deploy
from frontier import frontier,summary

HORIZONS=(12,20,50)

def splits():
    out={}
    for file in ['seen','unseen']:
        with np.load(ROOT/(file+'.npz')) as f:
            x,tm,scene=f['x'],f['times'],f['scene']
        z=np.where(x[...,0]<0,-1,2*(x[...,5]>0)+(x[...,13]>0))
        if file=='seen':
            ids=sorted(set(scene))
            random.Random(712).shuffle(ids)
            fit_ids=np.isin(scene,ids[:2*len(ids)//3])
            partition=dict(fit=fit_ids,tune=~fit_ids)
        else:
            partition=dict(test=np.ones(len(scene),bool))
        for k,mask in partition.items():
            out[k]=z[mask],tm[mask],scene[mask],np.flatnonzero(mask)
    return out

def diagnostics(z,tm):
    out={}
    for b in HORIZONS:
        y=(tm<=b).astype(int)
        curve=frontier(z,y)
        out[str(b)]=dict(fixed=int(y.sum(0).max()),
            initial=curve[-1][2],history=curve[0][2],
            hindsight=int(y.max(1).sum()),**summary(curve,len(z)))
    return out

def tie_audit(data):
    z0,a,_,_=data['fit']
    z1,b,_,_=data['test']
    def choices(z):
        return np.array(list(itertools.product(range(6),repeat=2)))[:,z[:,0]]
    policies=choices(z0)
    v=(a[np.arange(len(a)),policies]<=12).sum(1)
    on_test=(b[np.arange(len(b)),choices(z1)]<=12).sum(1)
    winners=np.flatnonzero(v==v.max())
    return dict(fit_clock=(a<=12).sum(0).tolist(),test_clock=(b<=12).sum(0).tolist(),
                tied_initial=[dict(actions=list(divmod(int(i),6)),test=int(on_test[i])) for i in winners])

def run():
    data=splits()
    result={k:dict(n=len(z),diagnostics=diagnostics(z,tm),fits={})
            for k,(z,tm,_,_) in data.items()}
    z0,tm0,_,_=data['fit']
    paths=[]
    rules={}
    for mode in ['clock','initial','always','selective']:
        for c in COSTS if mode=='selective' else [0]:
            tag=mode+('_'+str(c) if mode=='selective' else '')
            _,plan=fit(z0,(tm0<=12).astype(int),c,mode)
            rules[tag]=plan
            for split,(z,tm,scene,idx) in data.items():
                t,q,mask,fallback=deploy(plan,z,mode=='always')
                terminal=tm[np.arange(len(z)),t]
                def counts(m):
                    return dict(n=int(m.sum()),successes=[int(np.sum(terminal[m]<=b)) for b in HORIZONS],
                                reads=int(q[m].sum()),fallbacks=int(fallback[m].sum()))
                row=counts(np.ones(len(z),bool))
                row['net12']=[(row['successes'][0]-row['reads']*p/UNIT)/row['n'] for p in COSTS]
                if split=='test':
                    row['layout']={str(s):counts(scene==s) for s in np.unique(scene)}
                result[split]['fits'][tag]=row
                paths.extend(zip([split]*len(z),idx,scene,[tag]*len(z),t,mask,q,fallback,terminal))
    return dict(horizons=HORIZONS,prices=[p/UNIT for p in COSTS],rules=rules,tie_audit=tie_audit(data),**result),paths

if __name__=='__main__':
    results,rows=run()
    (ROOT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    with (ROOT/'traces.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['partition','archive_index','scene','rule','clock_index','query_mask','queries','fallback','terminal_command'])
        writer.writerows(rows)
    for split in ['fit','tune','test']:
        r=results[split]
        print(split,r['n'])
        for b,d in r['diagnostics'].items():
            print(b,d['fixed'],d['initial'],d['history'],d['hindsight'],d['break_even'])
        for mode,k in r['fits'].items():
            print(mode,k['successes'],k['reads'],k['fallbacks'])
    print(results['test']['fits']['selective_50']['layout'])
    print(results['test']['fits']['initial']['layout'])
