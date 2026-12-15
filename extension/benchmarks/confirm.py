"""Replication of BabyAI protocols on disjoint draws. Run from benchmarks."""
import json
import csv
import sys
from pathlib import Path
import numpy as np
from prefix import train_prefix,apply,codes,audit
sys.path.insert(0,str(Path('babyai').resolve()))
from analyze import GRID,reactive,train,choose,selected,LEVELS,CLOCKS

MS=[float('inf'),80,40,20,10,1]


def compare(values,baseline):
    # Each seed contributes one integer net count from -5 to 5; resample
    # jointly across policies and fits, independently across fixed levels.
    d=values-baseline
    rng=np.random.default_rng(202701)
    net=d.sum(1)
    fits=d.shape[1]
    draws=[]
    for row in net:
        p=np.bincount(row+fits,minlength=2*fits+1)/len(row)
        draws.append(rng.multinomial(len(row),p,10000)@np.arange(-fits,fits+1)/(len(row)*fits))
    return dict(rate=values.mean(),levels=values.mean((1,2)).tolist(),gain=d.mean(),
                fits=d.mean((0,2)).tolist(),wins=int((d>0).sum()),losses=int((d<0).sum()),
                ci=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist())


def run():
    data={}
    for split,start,n in [('fit',15000,2400),('tune',20000,900),('test',60000,2000)]:
        raw=np.load('babyai/fresh_'+split+'.npz')
        assert raw['n']==n and raw['start']==start
        data[split]=raw['x'],raw['y']
    details=[]
    results={}
    with open('confirmation.csv','w',newline='') as f:
        writer=csv.writer(f)
        for j,level in enumerate(LEVELS):
            x,y=[p[j] for p in data['test']]
            z=codes(x)
            detail=dict(level=level,ceiling=audit(z,y),fits=[])
            detail['initial']=audit(np.repeat(z[:,[0]],z.shape[1],axis=1),y)
            for i in range(5):
                a,b=[p[j,480*i:480*(i+1)] for p in data['fit']]
                c,d=[p[j,180*i:180*(i+1)] for p in data['tune']]
                clock=int(d.sum(0).argmax())
                rule=max(GRID,key=lambda r:selected(d,reactive(c,r)).sum())
                models=[train_prefix(codes(a),b,m) for m in MS]
                k=int(np.argmax([selected(d,apply(model,codes(c))).sum() for model in models]))
                detail['fits'].append(dict(clock=CLOCKS[clock],reactive=rule,min_support=str(MS[k])))
                decisions=dict(clock=np.full(len(x),clock),frontier=np.full(len(x),5),door=np.zeros(len(x),int),
                               reactive=reactive(x,rule),trees=choose(x,train(a,b,j)),
                               raw=apply(models[-1],z),prefix=apply(models[k],z),fitclock=np.full(len(x),models[0][0]))
                if not j and not i:writer.writerow(['level','fit','seed',*decisions])
                for k,v in decisions.items():
                    results.setdefault(k,[]).append(selected(y,v))
                for idx in range(len(y)):
                    writer.writerow([j,i,60000+100000*j+idx,*[CLOCKS[t[idx]] for t in decisions.values()]])
            details.append(detail)
    values={k:np.array(rows).reshape(4,5,-1) for k,rows in results.items()}
    report={k:compare(v,values['clock']) for k,v in values.items()}
    report['paired_prefix_vs_fitclock']=compare(values['prefix'],values['fitclock'])
    report['paired_prefix_vs_reactive']=compare(values['prefix'],values['reactive'])
    report['details']=details
    Path('confirmation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['prefix'],report['trees'])


if __name__=='__main__':
    run()
