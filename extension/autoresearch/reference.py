"""Cross-check terminal scores using eight reviewed, SHA-256 pinned notebook cells."""
from pathlib import Path
import json, sys, hashlib, itertools, contextlib, io
import numpy as np
from loop import TASKS, ROOT, radii, SIGN

def scorer(i,base):
    info=json.loads((ROOT/'inventory.json').read_text())[i-1]
    f=base/info['notebook'].split('/main/')[-1]
    if hashlib.sha256(f.read_bytes()).hexdigest()!=info['notebook_hash']: raise ValueError(f)
    j,digest=json.loads((ROOT/'cells.json').read_text())[str(i)]
    cell=[c for c in json.loads(f.read_text())['cells'] if c['cell_type']=='code'][j]
    src=''.join(cell['source'])
    if hashlib.sha256(src.encode()).hexdigest()!=digest:raise ValueError(i)
    import scipy.spatial.distance
    env={'np':np,'scipy':scipy,'print':lambda *a,**kw:None}
    if i==3:
        solution=compile(src,f.name,'exec')
        def compare(x):
            env['convolution_2']=np.convolve(x,x)
            exec(solution,env)
            return env['C_lower_bound']
        return compare
    if i==39: # no JIT dependency needed, identical calculation
        src=src.replace('import numba','').replace('njit = numba.njit','').replace('@njit','')
    if i==61:src=src.split('get_score(solution, 15)')[0]
    exec(compile(src,f.name,'exec'),env)
    if i==2:return lambda x:-env['evaluate_sequence'](x.tolist())
    if i in [33,34]:return env['get_score']
    if i==36:return lambda x:env['check_construction'](x,radii(x),len(x))['sum_of_radii']
    if i==39:return lambda x:env['get_score'](x,len(x))
    if i==41:return lambda x:env['calculate_polytope_volume'](x,len(x),3)
    if i==61:return lambda x:env['get_score'](x.tolist(),len(x))
    raise KeyError(i)

def audit(base):
    stats=[]
    for i in TASKS:
        ref=scorer(i,base)
        for kind in ['test','warm_test']:
            d=np.load(ROOT/'data'/f'{i}_{kind}.npz')
            xs=d['x'][:,16:]
            u=d['u'][:,16:]
            vals=np.array([ref(x) for x in xs.reshape(-1,*xs.shape[2:])]).reshape(u.shape)
            np.testing.assert_allclose(vals,u,rtol=1e-10,atol=1e-10)
            stats.append(dict(id=i,split=kind,checked=u.size,max_error=float(abs(u-vals).max())))
            print(stats[-1],flush=True)
    (ROOT/'reference.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':audit(Path(sys.argv[1]))
