"""Exploratory covariance audit and block-level planning from existing ASTRA logs."""
from collections import defaultdict
import csv
import json
import numpy as np
from report import load,lab,ROOT
from study import covariance


def covariance_check():
    records,test = load()
    audit = []
    for campaign,values in zip(records,test,strict=True):
        chosen,logs = campaign['methods']['adaptive']
        paired = campaign['methods']['PPP'][0]
        scale = lab.fit(campaign['task'])[1][0].mean()
        for j in (1,2):
            active = logs[j-1]['order'][:8//(2**j)]
            oracle = covariance(active,values.T)/(scale**2)
            audit.append([j,logs[j]['arm']=='F',oracle,
                          (values[:,chosen]-values[:,paired]).mean()/scale])
    z = np.array(audit)
    out = []
    for j in [1,2]:
        for fresh in (True,False):
            c = z[(z[:,0]==j)&(z[:,1]==fresh),2]
            out.append(dict(round=j+1,fresh=fresh,n=len(c),positive=int((c>0).sum()),
                            mean=float(c.mean()),median=float(np.median(c))))
    return out


def plan():
    def read(file,arm,score,circle):
        with file.open() as f:
            rows = list(csv.DictReader(f))
        if circle:
            rows = rows[:48]
        by_block = defaultdict(lambda:defaultdict(dict))
        for r in rows:
            stratum = r['prepared'] if circle else r['known']
            by_block[r['block']][stratum][r[arm]] = float(r[score])
        groups = defaultdict(list)
        for block in by_block.values():
            if circle:
                key = next(iter(block))
            else:
                key = 'both'
            groups[key].append(np.mean([s['True']-s['False'] for s in block.values()]))
        return np.array(list(groups.values()))

    def estimates(x,targets,per_block,seed):
        # Estimate the variance of an equal-stratum mean for one total block.
        rng = np.random.default_rng(seed)
        v = np.var(x,axis=1,ddof=1).mean()
        boot = rng.choice(x[0],(20000,x.shape[1])).var(1,ddof=1)/len(x)
        if len(x)>1:
            boot += rng.choice(x[1],(20000,x.shape[1])).var(1,ddof=1)/len(x)
        def count(variance,d):
            return np.ceil((1.959964+.841621)**2*variance/(d*d*len(x))).astype(int)*len(x)
        return dict(mean=float(x.mean()),blocks=x.size,sd=float(np.sqrt(v)),designs=[
            dict(target=d,blocks=int(count(v,d)),sessions=int(per_block*count(v,d)),
                 sensitivity=np.quantile(count(boot,d),[.1,.9],method='inverted_cdf').tolist())
            for d in targets])

    circle = read(ROOT.parent/'live/results.csv','shared','test',True)
    spencer = read(ROOT.parents[1]/'costs/live/results.csv','feedback','score',False)
    return {'circle':estimates(circle,[.001,.002,.003],2,6070),
            'spencer':estimates(spencer,[.01,.02,.03],4,6071)}


if __name__=='__main__':
    out = dict(covariance=covariance_check(),planning=plan())
    (ROOT/'diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
