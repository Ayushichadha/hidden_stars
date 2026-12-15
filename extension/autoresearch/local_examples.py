"""Rescore numeric literals from the local AlphaEvolve problem repository.

Run python local_examples.py /path/to/alphaevolve_repository_of_problems
at 8f447457957deac61e28bf1676746f0753b3b2f8. Cell indices are zero based.
Only literal constants and containers are read. Notebook code is never run.
"""
import ast
import hashlib
import json
from itertools import combinations, permutations
from math import log, comb
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from scipy.signal import fftconvolve
from scipy.special import eval_legendre


def literal(e):
    if isinstance(e, ast.Call) and ast.unparse(e.func) in ('np.array','np.float64'):
        return literal(e.args[0])
    if isinstance(e, (ast.Tuple, ast.List)):
        return [literal(a) for a in e.elts]
    if isinstance(e, ast.Dict):
        return {literal(k):literal(v) for k,v in zip(e.keys, e.values)}
    x = ast.literal_eval(e)
    assert isinstance(x, (float, int, complex))
    return x


def lifted_min(points):
    """Smallest absolute determinant over quintuplets. Exact for these grids."""
    x = np.c_[points, np.sum(points**2, axis=1)]
    ids = np.array(list(combinations(range(len(x)), 5)))
    m = x[ids[:,1:]] - x[ids[:,:1]]
    # |det| <= 24 * 11^3 * (3*11^2), with integer intermediates.
    d = np.zeros(len(m), dtype=np.int64)
    for p in permutations(range(4)):
        inv = sum(a>b for a,b in combinations(p, 2))
        d += (-1)**inv * np.prod(m[:, np.arange(4), p], axis=1)
    return int(abs(d).min())


def cubes(x):
    a = Rotation.from_euler('xyz',x[:,3:],degrees=True).as_matrix()
    c = x[:,:3]
    r = np.abs(a).sum(axis=2)/2
    side = float(((c+r).max(0)-(c-r).min(0)).max())
    gaps=[]
    for i,j in combinations(range(len(x)),2):
        axes = np.vstack([a[i].T,a[j].T,np.cross(a[i].T[:,None],a[j].T).reshape(-1,3)])
        axes = axes[np.linalg.norm(axes,axis=1)>1e-12]
        axes /= np.linalg.norm(axes,axis=1,keepdims=True)
        gaps.append((abs(axes@(c[i]-c[j])) -
                     (abs(axes@a[i])+abs(axes@a[j])).sum(1)/2).max())
    return side,float(min(gaps))


def run(root):
    output = {}
    def read(i,j):
        h = (root/f'problems/{i}.html').read_text()
        name = re.search('main/(experiments/.*?ipynb)',h)[1]
        raw = (root/name).read_bytes()
        cell = json.loads(raw)['cells'][j]
        src = ''.join(cell['source'])
        vals = {}
        for node in ast.parse(src).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                vals.setdefault(node.targets[0].id,node.value)
        def val(key):
            return np.asarray(literal(vals[key]))
        def add(metric,value,caveat='',**more):
            assert np.isfinite(value)
            output.setdefault(str(i),[]).append(dict(
                notebook=name,sha256=hashlib.sha256(raw).hexdigest(),cell_zero_based=j,
                cell_id=cell['metadata'].get('id',cell.get('id')),metric=metric,
                value=float(value),caveat=caveat,**more))
        return vals,val,add

    for j in (46,49,52,54,56,58,60):
        _,get,add=read(2,j)
        x=get('best_sequence')
        assert x.min()>=0 and x.sum()>0
        add('Normalized first autoconvolution peak',2*len(x)*np.convolve(x,x).max()/x.sum()**2,
            'Reversal in cell 46 preserves peak.',size=len(x))
    _,get,add=read(3,91)
    x=get('heights_sequence_2')
    assert x.min()>=0 and x.sum()>0
    y=fftconvolve(x,x)
    assert abs(y.sum()/x.sum()**2-1)<1e-10
    add('L2 squared / (L1 times peak)',(2*y@y+y[1:]@y[:-1])/(3*y.sum()*y.max()),
        'FFT and piecewise linear integration with zero endpoints.',size=len(x))
    _,get,add=read(7,1)
    x=np.unique(get('A')[:,None]*(89**2+89+1)+get('B'))
    diffs=set((x[:,None]-x).ravel())
    n=next(k for k in range(1,int(x.max())+2) if k not in diffs)-1
    add('Size squared divided by covered difference interval length',len(x)**2/n,
        size=len(x),covered=n)
    _,get,add=read(20,2)
    x=get('best_roots')
    excess=max(0.,float(abs(x).max()-1))
    x=x/np.maximum(abs(x),1)
    z=np.roots(np.polyder(np.poly(x)))
    add('Maximum distance to closest critical point',abs(x[:,None]-z).min(1).max(),
        'Projected to the unit disk. No training penalty. Sensitive to polynomial root error.',
        preprojection_excess=excess,degree=len(x))
    vals,get,add=read(28,4)
    for name,mode in [('c_plus_results','max'),('c_minus_results','min')]:
        picks=literal(vals[name])
        for key in sorted(picks)[:3]:
            _,v=picks[key]
            assert np.isin(v,[-1,1]).all()
            a=abs(np.fft.rfft(v,2**20))
            add(mode+' sampled modulus / sqrt(number of signs)',getattr(a,mode)()/np.sqrt(len(v)),
                'First three by key. FFT grid only. Formula follows statement, notebook uses sqrt(length + 1).',
                size=len(v),published_key=key)
    vals,get,add=read(32,2)
    for name in vals:
        if name.startswith('spherical_design_'):
            x=get(name)
            n=len(x)
            t=int(name[-5:-3])
            assert x.shape==(n,3) and t in (15,19,21)
            x=x/np.linalg.norm(x,axis=1)[:,None]
            gram=x@x.T
            e=sum((2*k+1)*eval_legendre(k,gram).sum() for k in range(1,t+1))
            add('Sum of harmonic residuals',e,'Numerical residual after normalization. Cancellation can yield tiny negative values.',
                size=n,degree=t,within_1e_8=bool(abs(e)<1e-8))
    for i,j,key in [(33,5,'thomson_results'),(34,4,'tammes_results')]:
        vals,get,add=read(i,j)
        for n,v in literal(vals[key]).items():
            x=np.asarray(v)
            assert x.shape==(n,3)
            d=pdist(x/np.linalg.norm(x,axis=1)[:,None])
            assert np.min(d)>0
            add('Coulomb energy' if i==33 else 'Minimum chord',(1/d).sum() if i==33 else d.min(),
                'Normalized each vector as in notebook.',size=n)
    _,get,add=read(35,1)
    side,gap=cubes(get('placements_no_intersection'))
    add('Bounding cube side',side,'Separating axis test on rounded placements. Negative gap indicates overlap.',
        min_axis_gap=gap,within_1e_7=bool(gap>=-1e-7))
    for j,n in [(3,26),(6,32),(13,21)]:
        _,get,add=read(36,j)
        x=get(f'centers_{n}')
        r=get(f'radii_{n}')
        sides=np.array([get('width_21'),get('height_21')]) if n==21 else np.ones(2)
        assert abs(sides.sum()-2)<1e-12 and min(r)>0
        gap=min((np.minimum(x,sides-x)-r[:,None]).min(),
                (pdist(x)-(r[:,None]+r)[np.triu_indices(n,1)]).min())
        add('Sum of radii',r.sum(),'Negative gap indicates overlap or boundary violation.',
            size=n,min_gap=float(gap),within_1e_12=bool(gap>=-1e-12))
    _,get,add=read(39,4)
    x=get('best_sequence_20000')
    assert x.min()>=0
    x=x/x.sum()
    y=fftconvolve(fftconvolve(x,x),x)
    assert abs(y.sum()-1)<1e-12
    p=x[1:]@np.cumsum(y)[1:2*len(x)-2:2]
    add('Strict win probability',p,'Normalized printed masses. FFT convolution.',
        minus_stored=float(p-get('best_score_found_20000')))
    for i,j,key in [(42,1,'best_list'),(44,10,'solution_1')]:
        _,get,add=read(i,j)
        x=np.unique(get(key))
        s=len(np.unique(x[:,None]+x))
        d=len(np.unique(x[:,None]-x))
        add('Sum-difference lower bound',log(s/len(x))/log(d/len(x)) if i==42
            else 1+log(d/s)/log(2*max(x)+1),
            'Small example only on #44.' if i==44 else 'Distinct integers only.',
            size=len(x),sums=s,differences=d)
    _,get,add=read(59,1)
    for n in (64,100):
        x=get('sol_'+str(n))
        assert np.issubdtype(x.dtype,np.integer) and x.min()>=0 and x.max()<n
        d=((x[:,None]-x)**2).sum(2)
        assert (np.diff(np.sort(d,axis=1))>0).all()
        add('Number of points',len(x),'All squared distances from each point distinct, including flat cases.',grid=n)
    _,get,add=read(60,1)
    for n in range(7,13):
        x=get(f'construction_n_{n}_{n}_{n}')
        assert np.issubdtype(x.dtype,np.integer) and x.min()>=0 and x.max()<n
        m=lifted_min(x)
        assert m>0
        add('Number of points',len(x),'Exact determinant check for every quintuple.',
            grid=n,quintuples=comb(len(x),5),min_abs_det=m)
    _,get,add=read(61,1)
    x=abs(get('solution'))
    x/=np.maximum(x.sum(1),1)[:,None]
    n=len(x)
    bits=np.arange(2**n)[:,None]>>np.arange(n)&1
    z=np.where(bits,x[:,1],-x[:,0])
    e=abs(2*np.cumsum(z,axis=1)-z.sum(1)[:,None])
    add('Minimax discrepancy, all cuts',e.max(1).min(),
        'Notebook omits final cut. Report both. All sign choices enumerated after notebook normalization.',
        notebook_cuts=float(e[:,:-1].max(1).min()),assignments=len(e))
    return output


if __name__=='__main__':
    out=run(Path(sys.argv[1]))
    Path('local_examples.json').write_text(json.dumps(out,indent=2)+'\n')
    for i,rows in out.items():
        print(i,len(rows),[round(e['value'],9) for e in rows])
