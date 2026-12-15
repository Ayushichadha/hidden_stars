"""Smoke-test every Arena objective listed by the archived public API."""
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import re
import sys

HERE=Path(__file__).resolve().parent
COMMIT='5baf6361a3e0e2123edb98f676ef44f7ab081ad6'
BASE='https://github.com/vinid/einstein-arena/blob/'+COMMIT+'/web/src/lib/problems/'
TAO={'spencer-discrepancy':'10c','no-three-in-line-75':'98a','sidon-45-set':'5b',
     'ring-loading-15':'95a','shannon-capacity-c7-5':'9a',
     'first-autocorrelation-inequality':'1a','erdos-min-overlap':'1b',
     'second-autocorrelation-inequality':'1c','third-autocorrelation-inequality':'1d'}


def example(slug):
    if slug=='sorting-network-16':
        # Numerical data from https://bertdobbelaere.github.io/sorting_networks.html#N16L60D10
        return 'Dobbelaere N16L60D10', {'comparators':[
            [0,13],[1,12],[2,15],[3,14],[4,8],[5,6],[7,11],[9,10],
            [0,5],[1,7],[2,9],[3,4],[6,13],[8,14],[10,15],[11,12],
            [0,1],[2,3],[4,5],[6,8],[7,9],[10,11],[12,13],[14,15],
            [0,2],[1,3],[4,10],[5,11],[6,7],[8,9],[12,14],[13,15],
            [1,2],[3,12],[4,6],[5,7],[8,10],[9,11],[13,14],
            [1,4],[2,6],[5,8],[7,10],[9,13],[11,14],
            [2,4],[3,6],[9,12],[11,13],
            [3,5],[6,8],[7,9],[10,12],
            [3,4],[5,6],[7,8],[9,10],[11,12],
            [6,7],[8,9]]}
    n,d={'kissing-number-d11-605':(605,11),'kissing-number-d12':(841,12),
         'kissing-number-d12-842':(842,12)}[slug]
    rng=random.Random(905)
    return 'local random integer vectors',{'vectors':[[rng.randint(-100,100) for _ in range(d)] for _ in range(n)]}


def main(repo):
    specs=json.loads((HERE/'arena-api.json').read_text())
    raw=(HERE/'arena-digests.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='30c551db4417a41ee4104a65b0bba432ab12a469a9424671e57048f2688478c5':
        raise ValueError('Changed digest manifest')
    hashes=json.loads(raw)
    baselines={}
    for p in sorted((repo/'web/data/baselines').glob('*.json')):
        for slug,entry in json.loads(p.read_text()).items():
            baselines.setdefault(slug,[]).append((p.stem,entry['solution']))
    rows=[]
    for item in sorted(specs,key=lambda p:p['id']):
        slug=item['slug']
        source=(repo/'web/src/lib/problems'/(slug+'.ts')).read_text()
        body=re.search(r'verifier: \x60([^\x60]+)\x60',source).group(1).replace('\\\\','\\')
        if hashlib.sha256(body.encode()).hexdigest()!=hashes[slug]:
            raise ValueError('Unrecognized version for '+slug)
        ns={}
        exec(compile(body,slug,'exec'),ns)
        ae=re.search(r'Problem 6\.(\d+)',source)
        record=dict(**item,under_review='Under active review' in source,
                    source_hidden='hidden: true' in source,
                    ae_reference=ae.group(1) if ae else '',tao_related=TAO.get(slug,''),
                    problem_url='https://einsteinarena.com/problems/'+slug,source_url=BASE+slug+'.ts')
        examples=baselines[slug] if slug in baselines else [example(slug)]
        results={}
        for name,solution in examples:
            try:
                score=ns['evaluate'](solution)
                results[name]=float(score) if math.isfinite(score) else 'nonfinite'
            except Exception as err:
                results[name]=type(err).__name__+': '+str(err)
        print(slug,results,flush=True)
        rows.append(dict(**record,tests=len(results),finite=sum(isinstance(v,float) for v in results.values()),
                         scores=json.dumps(results,sort_keys=True)))
    with (HERE/'arena.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
