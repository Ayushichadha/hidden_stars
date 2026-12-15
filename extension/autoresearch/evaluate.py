import csv, json, gzip, hashlib
import numpy as np
from loop import ROOT,TASKS,SIGN
from controllers import read,develop,rules,notation
from research_loop import search,deploy
from codex_rule import decide

def intervals(d,draws):
    b=d[draws].mean(1)
    return np.quantile(b,[.025,.975,.025/8,1-.025/8]).tolist()

def evaluate(i,regime,stream,log):
    prefix='' if regime=='cold' else 'warm_'
    train=read(i,prefix+'fit')
    bundle=develop(i,prefix)
    plans={}
    for use_memory in [False,True]:
        fit,rows=search(i,train,use_memory,regime)
        log.extend(rows)
        plans['archive' if use_memory else 'greedy_edit']=fit
    dev=read(i,prefix+'valid')
    d=read(i,prefix+'test')
    u=d['u']
    n=len(u)
    idx=np.arange(n)
    policies,trace=rules(i,d,bundle,decide)
    programs={}
    for key,fit in plans.items():
        policy,ins=deploy(d,fit)
        dev_plan,_=deploy(dev,fit)
        policies[key]=policy
        trace[key]=[ins]*n
        programs[key]=dict(instructions=ins,valid_gain=float((dev['u'][np.arange(len(dev_plan)),16+dev_plan]-dev['u'][:,16+bundle[2]]).mean()))
    y=u[:,16:]
    c=bundle[2]
    base=y[:,c]
    draws=np.random.default_rng(4600+i).integers(n,size=(10000,n))
    means=y.mean(0)
    out=dict(task=TASKS[i],regime=regime,n=n,sense='min' if SIGN[i]<0 else 'max',
             start=float(SIGN[i]*u[:,1].mean()),plan=notation(c),
             all_plans={notation(k):v*SIGN[i] for k,v in enumerate(means)},
             winner=notation(means.argmax()),oracle_gain=float((y.max(1)-base).mean()),programs=programs,policies={})
    for key,a in policies.items():
        val=y[idx,a]
        diff=val-base
        estimate=diff.mean()
        freq=means[a].mean()-base.mean()
        lo,hi,adjlo,adjhi=intervals(diff,draws)
        r=out['policies'][key]=dict(mean=SIGN[i]*val.mean(),gain=estimate,ci=[lo,hi],adjusted=[adjlo,adjhi],
             changed=int((a!=c).sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
             frequency=freq,assignment=estimate-freq)
        if key=='trees':
            temp=val[:,None]-y
            width=np.quantile(np.max(np.stack([abs(z[draws].mean(1)-z.mean()) for z in temp.T]),axis=0),.95)
            r.update(worst=float(temp.mean(0).min()),band=width,vs_initial=float((val-y[idx,policies['initial']]).mean()))
        if key=='archive':
            diff_edit=val-y[idx,policies['greedy_edit']]
            r.update(vs_greedy_edit=diff_edit.mean(),vs_greedy_ci=intervals(diff_edit,draws)[:2])
        for k,p in enumerate(a):
            codes=[int(2**t+(p>>(4-t))) for t in range(5)]
            row=dict(id=i,regime=regime,seed=int(d['seeds'][k]),policy=key,plan=notation(p),
                     nodes=codes,utilities=u[k,codes].tolist(),
                     evidence=trace[key][k] if key in trace else ['commit at start'])
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
    return out

def run():
    plans=[]
    log=[]
    with gzip.open(ROOT/'decisions.jsonl.gz','wt') as stream:
        for regime in ['cold','warm']:
            for i in TASKS:
                x=evaluate(i,regime,stream,log)
                plans.append(x)
                print(regime,i,x['plan'],x['winner'],x['policies']['trees']['gain'],x['policies']['trees']['adjusted'],flush=True)
    (ROOT/'comparison.json').write_text(json.dumps(plans,indent=2)+'\n')
    (ROOT/'edits.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in log))
    with open(ROOT/'policies.csv','w',newline='') as f:
        fields=['regime','task','plan','winner','sense','start','policy','mean','gain','ci','adjusted','changed','wins','losses','frequency','assignment']
        w=csv.DictWriter(f,fields,extrasaction='ignore')
        w.writeheader()
        for x in plans:
            for k,v in x['policies'].items():w.writerow({**x,**v,'policy':k})

if __name__=='__main__':run()
