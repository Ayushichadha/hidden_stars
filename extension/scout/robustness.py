"""Post hoc sensitivity to training seed and the two largest blocks of tree gains."""
import json
import numpy as np
import pandas as pd
from replay import ROOT, HERE, fit, select, partitions, read_data


def cross_seed():
    folder = ROOT/'papers/beyond-the-clock/results'
    paths = [folder,folder/'replications/seed1',folder/'replications/seed2']
    data=[]
    for path in paths:
        tab=pd.read_csv(path/'schedule_comparison.csv')
        assert 'adaptive' in tab.condition.iloc[0]
        assert list(tab.condition[1:])==[f'forced_[1,{k}]' for k in [2,4,6]]
        data.append(tab.token_accuracy.values)
    values=np.array(data)
    rows=[]
    for i in range(3):
        k=1+np.delete(values,i,axis=0)[:,1:].mean(0).argmax()
        rows.append(dict(seed=i,k=int(2*k),adaptive_pp=float(100*(values[i,0]-values[i,k]))))
    return rows


def refit(ids,x,y,v,excluded):
    keep=~np.isin(ids//110,excluded)
    ids,x,y,v=ids[keep],x[keep],y[keep],v[keep]
    choices={name:np.full(len(ids),-1) for name in ['clock','score','trees']}
    for tr,te in partitions(ids):
        choices['clock'][te]=y[tr].sum(0).argmax()
        for name in ['score','trees']:
            choices[name][te]=select(x[te],fit(x[tr],y[tr],name),name)
    assert all(np.all((a>=0)&(a<6)) for a in choices.values())
    counts={key:int(y[np.arange(len(y)),a].sum()) for key,a in choices.items()}
    return dict(excluded=excluded,n=len(y),valid=int(v.sum()),correct=counts,
                gain_pp={key:100*(count-counts['clock'])/int(v.sum()) for key,count in counts.items()})


if __name__=='__main__':
    data=read_data()
    result=dict(cross_seed=cross_seed(),
                refit=[refit(*data,excluded) for excluded in [[20,31],[20],[31]]])
    (HERE/'robustness.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
