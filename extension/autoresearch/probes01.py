"""Small feasible constructions for AlphaEvolve 1–13.

All scores are local evaluations of candidate witnesses. No claim of running
AlphaEvolve or solving an extremal problem. See the numbered statements at
https://google-deepmind.github.io/alphaevolve_repository_of_problems/problems/
and Sections 6.1–6.13 of arXiv:2511.02864. Independent implementation.
"""
from itertools import product
from math import pi, gamma

import numpy as np
from scipy.optimize import brentq


def _trial(seed, sense, init, score, propose, steps):
    """Independent search paths from a shared start. Common random numbers."""
    x = init(np.random.default_rng(seed))
    start = float(score(x))
    values = [start]
    for tactic in ('a', 'b'):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1111]))
        best, value = x, start
        for _ in range(steps):
            y = propose(rng, best, tactic)
            v = float(score(y))
            assert np.isfinite(v)
            if (v < value if sense == 'min' else v > value):
                best, value = y, v
        assert float(score(best)) == value
        values.append(value)
    return values


def _kakeya(seed):
    # Representatives of projective directions with first nonzero entry 1.
    directions = np.array([p for p in product(range(3), repeat=3)
                           if any(p) and next(v for v in p if v) == 1])
    assert len(directions) == 13
    def score(anchors):
        lines = (anchors[:, None, :] + np.arange(3)[None, :, None] * directions[:, None, :]) % 3
        points = set(map(tuple, lines.reshape(-1, 3).tolist()))
        # Check from the resulting point set, without relying on anchors.
        for d in directions.tolist():
            assert any(all(tuple((u + k*v) % 3 for u,v in zip(p,d)) in points
                           for k in (1,2)) for p in points)
        return len(points)

    def proposal(rng, best, tactic):
        y = best.copy()
        j = rng.choice(13, 3, replace=False)[:(3 if tactic == 'a' else 1)]
        y[j] = rng.integers(3, size=(3,3))[:len(j)]
        return y

    return _trial(seed, 'min', lambda rng: rng.integers(3,size=(13,3)),score,proposal,32)


def _step_score(i, x):
    """Piecewise constant f. Convolution is linear between consecutive knots.

    Each knot height is bin width times a discrete convolution coefficient.
    Thus extrema on the specified domains occur at knots. For #3 integrate
    each squared linear segment, including the ramps to zero at both ends.
    """
    n = len(x)
    assert n%2 == 0 and x.dtype.kind == 'i' and np.max(abs(x)) <= 100
    assert (x >= 0).all() or i == 4
    total = int(x.sum())
    assert total > 0
    if i == 5:
        assert total == n*10 and np.max(x) <= 20
        return 2 * np.correlate(x, 20-x, 'full').max() / (400 * n)
    if i == 6:
        # Support length 2. Shift 1 corresponds to knot n/2.
        knots = np.correlate(x,x,'full')[n-1:n+n//2]
        assert len(knots) == n//2+1 and knots[0] == x@x
        return n*knots.min()/(2*total**2)
    b = np.convolve(x,x)
    assert int(b.sum()) == total**2
    if i == 3:
        return (2*(b@b)+b[1:]@b[:-1])/(3*total**2*b.max())
    assert i in (2,4)
    return 2*n*np.max(abs(b))/total**2


def _step(i,seed):
    def init(rng):
        if i == 5:
            v = rng.integers(0,21,16)
            return rng.permutation(np.r_[v,20-v])
        x = rng.integers(-5 if i==4 else 1,17,32)
        if i == 4:
            x[:2] = [-5,16]
            if x.sum() < 20:
                x[2:] = 8
        return x

    def proposal(rng,x,tactic):
        y = x.copy()
        lower = -10 if i == 4 else 0
        for pair in rng.permutation(len(y))[:(8 if tactic=='a' else 2)].reshape(-1,2):
            a,b = pair
            amount = min(y[a]-lower, 20-y[b], int(rng.integers(1,9)))
            y[a] -= amount
            y[b] += amount
        return y

    return _trial(seed, 'max' if i in (3,6) else 'min', init,
                  lambda x: _step_score(i,x), proposal, 40)


def _basis(seed):
    n = 36
    def build(rng,keep=()):
        selected = list(keep)
        gaps = {abs(int(u)-int(v)) for u in selected for v in selected if u!=v}
        for b in rng.permutation(n+1).tolist():
            if len(gaps) == n:
                break
            if b not in selected:
                gaps.update(abs(u-b) for u in selected)
                selected.append(b)
        return selected

    def score(s):
        assert len(s) == len(set(s)) and set(range(1,n+1)) <= {x-y for x in s for y in s}
        return len(s)**2/n

    def proposal(rng,best,tactic):
        keep = rng.permutation(best).tolist()[4:] if tactic=='b' else ()
        return build(rng,keep)

    return _trial(seed,'min',build,score,proposal,32)


def _kissing(seed):
    # Norm two gives exact tangency to the central unit ball.
    # Include ±2e_i and all signed permutations of (1,1,1,1,0,0).
    v = np.array([p for p in product(range(-1,2),repeat=6) if sum(t*t for t in p)==4])
    axes = np.eye(6,dtype=int)*2
    points = np.vstack([v,axes,-axes])
    assert points.shape==(252,6)
    blocked = points@points.T>2

    def build(rng,keep=()):
        choices = list(keep)
        used = blocked[choices].any(axis=0)
        for j in rng.permutation(len(points)):
            if not used[j]:
                choices.append(j)
                used |= blocked[j]
        return choices

    def score(s):
        x = points[s]
        assert np.all((x*x).sum(axis=1)==4)
        q = x[:,None,:]-x[None,:,:]
        assert np.all((q*q).sum(axis=2)[np.triu_indices(len(s),1)] >= 4)
        return len(s)

    def proposal(rng,best,tactic):
        keep = rng.permutation(best).tolist()[8:] if tactic=='b' else ()
        return build(rng,keep)

    return _trial(seed,'max',build,score,proposal,24)


def _events(x,v,triangle=False):
    """Heights where two moving endpoints can change order, in [0,1]."""
    base = np.r_[x,x+4]
    velocity = np.r_[v,v-(4 if triangle else 0)]
    den = velocity[None,:]-velocity[:,None]
    num = base[:,None]-base[None,:]
    z = num[den!=0]/den[den!=0]
    return np.unique(np.r_[0.,z[(z>0)&(z<1)],1.])


def _triangles(x):
    # Coordinates scaled by 4*n in the horizontal direction. Between endpoint
    # events, horizontal union length is affine and midpoint integration exact.
    n = len(x)
    v = 4*np.arange(1,n+1)
    z = _events(x,v,True)
    mid = (z[1:]+z[:-1])/2
    width = 4*(1-mid)
    left = np.sort(x+mid[:,None]*v,axis=1)
    length = width+np.minimum(np.diff(left,axis=1),width[:,None]).sum(axis=1)
    assert (length>=width-1e-10).all() and (length<=n*width+1e-10).all()
    return np.diff(z)@length/(4*n)


def _prisms(x):
    # Notebook geometry. All four top corners have height one. A common shear
    # changes slopes from 1..n to 0..n-1 without changing the union volume.
    n = 3
    v = 4*np.array(list(product(range(n),repeat=2)))
    assert x.shape == v.shape
    z = np.union1d(*[_events(x[:,j],v[:,j]) for j in (0,1)])
    # Union area is quadratic between consecutive events. Two-point Gaussian
    # quadrature integrates it exactly up to roundoff.
    half = np.diff(z)/2
    h = ((z[1:]+z[:-1])[:,None]/2 + half[:,None]*np.array([-1,1])/np.sqrt(3)).ravel()
    boxes = x+h[:,None,None]*v
    cuts = np.sort(np.concatenate([boxes,boxes+4],axis=1),axis=1)
    mid = (cuts[:,1:]+cuts[:,:-1])/2
    widths = np.diff(cuts,axis=1)
    inside = abs(mid[:,:,None,:]-boxes[:,None,:,:]-2)<=2
    mask = (inside[:,:,:,0] @ inside[:,:,:,1].transpose(0,2,1))
    area = (mask*widths[:,:,0,None]*widths[:,None,:,1]).sum(axis=(1,2))
    assert np.min(area) >= 16-1e-9 and np.max(area) <= 16*n*n+1e-9
    return half@area.reshape(-1,2).sum(axis=1)/(4*n)**2


def _needles(i,seed):
    def init(rng):
        return rng.integers(-8,9,size=(8,) if i==9 else (9,2))

    def proposal(rng,x,tactic):
        y = x.copy()
        k = rng.integers(len(y))
        y[k] += rng.choice([-1,1],size=y[k].shape)*(4 if tactic=='a' else 1)
        return y

    return _trial(seed,'min',init,_triangles if i==9 else _prisms,proposal,24)


def _hermite(p):
    """f = exp(-πx²) [H4(y)-12+b(H8(y)-1680)-eps], y = sqrt(2π)x.

    For the exp(-2πixξ) convention the Fourier transform equals f because
    H0, H4, H8 times this Gaussian all have eigenvalue 1.
    """
    eps, b = p
    assert eps > 0 and 0 <= b <= .002
    def poly(t):
        return (16*t-48)*t + b*(((256*t-3584)*t+13440)*t-13440)*t - eps
    # Polynomial in t=y² has second derivative >=32-10752*b for all t.
    assert 32-10752*b>0 and poly(0)<0 and poly(10)>0
    root = brentq(poly,0,10,xtol=1e-14)
    assert abs(poly(root)) < 1e-8
    return root/(2*pi)


def _lp(p):
    """In dimension 8, f=(1-at)(1-bt)² exp(-t), t=π|x|².
    The Fourier transform is another polynomial times the Gaussian.
    T(t^k) = k! L_k^(d-1)(t) under this identification, where d=n/2.
    """
    a,b = p
    assert 0 < a and 0 <= b < a
    d = 4
    u,v,w = a+2*b,2*a*b+b*b,a*b*b
    c = np.array([1-d*u+d*(d+1)*v-d*(d+1)*(d+2)*w,
                  u-2*(d+1)*v+3*(d+1)*(d+2)*w,
                  v-3*(d+2)*w,w])
    assert c[0] > 0 and np.all(c>=0)
    return 1/(gamma(d+1)*(4*a)**d*c[0])


def _gaussian(i,seed):
    lo,hi = np.array([[.001,0.],[4.,.002]] if i==11 else [[.12,0.],[.24,.05]])
    def init(rng):
        return rng.uniform(lo,hi)
    def proposal(rng,x,tactic):
        draw = init(rng)
        return draw if tactic=='a' else np.clip(x+.18*(draw-(lo+hi)/2),lo,hi)
    return _trial(seed,'min',init,_hermite if i==11 else _lp,proposal,32)


# A nonzero lattice coefficient with vector norm <=10 satisfies |k3|<=1,
# |k2|<=2 and |k1|<=4 by back substitution. The first column has norm <=10.
_KEYS = np.array([k for k in product(range(-4,5),range(-2,3),range(-1,2)) if any(k)])


def _density(p):
    a,b,c,x,y,z = p
    assert np.all((p[:3]>=6)&(p[:3]<=10)) and np.all(abs(p[3:])<=5)
    basis = np.array([[a,x,y],[0,b,z],[0,0,c]])
    vectors = _KEYS@basis.T
    sq = int(np.min(np.sum(vectors*vectors,axis=1)))
    assert 0 < sq <= a*a
    # Scaling by 2/sqrt(sq) gives minimum distance 2, hence unit spheres.
    return pi*sq**1.5/(6*a*b*c)


def _lattice(seed):
    lo = np.array([6]*3+[-5]*3)
    hi = np.array([10]*3+[5]*3)
    def init(rng):
        return rng.integers(lo,hi+1)
    def proposal(rng,x,tactic):
        y = init(rng)
        if tactic=='b':
            j = rng.integers(6)
            y[:j] = x[:j]
            y[j+1:] = x[j+1:]
        return y
    return _trial(seed,'max',init,_density,proposal,32)


_MOVES = '40 proposals. A transfers mass within four random pairs of bins, B within one.'
_GAUSS = '32 proposals. A redraws both parameters, B takes a clipped local step.'
_NEEDLE = '24 single-object proposals. A shifts by 1/n, B by 1/(4n) per horizontal axis.'
_META = {
    1: ('min', 'Size of a Kakeya set', '13 affine lines in F3 cubed',
        '32 proposals. A resamples three anchors, B one.',
        'Enumerate all 13 directions and verify a complete line in each using the union.',
        'Kakeya branch only. Increase prime and dimension and add Nikodym coverage separately.'),
    2: ('min', 'Peak convolution divided by squared mass', '32 nonnegative steps on [-1/4,1/4]',
        _MOVES,'Check nonnegativity, positive mass and convolution sum. Peak is a knot value.',
        'Increase resolution. Compare against linear-programming refinement at fixed bin count.'),
    3: ('max', 'Integral of squared convolution divided by its mass and peak',
        '32 nonnegative steps on [-1/4,1/4]',_MOVES,
        'Check nonnegativity and convolution mass. Integrate squared linear segments at all knots.',
        'Scale to longer sequences. Keep the two outer ramps in the integral.'),
    4: ('min', 'Absolute peak convolution divided by squared mass',
        '32 signed steps on [-1/4,1/4]',_MOVES,
        'Check positive total mass and signed convolution sum. Take the largest absolute knot.',
        'Bounded amplitudes and fixed per-start mass limit cancellation. Test wider ranges separately.'),
    5: ('min', 'Maximum overlap with the shifted complement',
        '32 steps of height k/20 on [-1,1]',_MOVES,
        'Check range, complement and unit mass. Evaluate all cross-correlation knots.',
        'Test finer height and support grids. Compare against continuous constrained updates.'),
    6: ('max', 'Minimum correlation on [0,1] divided by squared mass',
        '32 nonnegative steps on [0,2]',_MOVES,
        'Check positivity, zero lag and 17 correlation knots including shift one.',
        'Use the page objective. Linked notebook score_function instead samples a convolution maximum.'),
    7: ('min', 'Squared basis size divided by n', 'n=36 with basis in [0,36]',
        '32 proposals. A restarts greedily, B drops four elements and refills.',
        'Check distinct entries and all positive differences 1 to 36.',
        'Permit bases outside the target interval and test several lengths.'),
    8: ('max', 'Number of external touching unit spheres',
        'Dimension 6, 252 integral candidate centers of norm two',
        '24 proposals. A restarts greedily, B drops eight centers and refills.',
        'Check squared radius four and every pairwise squared distance at least four.',
        'The restricted shell cannot represent arbitrary centers. Increase dimension or vary shells.'),
    9: ('min', 'Area of triangle union', 'n=8 triangles with offsets on a 1/32 grid',
        _NEEDLE,'Integrate section lengths between endpoint crossings and check their bounds.',
        'Only the triangle area branch is tested. Add parallelograms and normalized scores separately.'),
    10: ('min', 'Volume of prism union', 'n=3 with nine square tubes and 1/12 offsets',
         _NEEDLE,'Integrate piecewise quadratic section areas between edge events and check their bounds.',
         'Follow notebook prisms with all top corners at height one. Page lists one upper vertex at zero.'),
    11: ('min', 'Product of the two eventual sign radii',
         '1D self-Fourier Hermite orders 0, 4 and 8 with negative value at zero',_GAUSS,
         'Check strict convexity in squared radius, sign bracket and residual of the unique positive root.',
         'Use higher orders with certified root isolation for harder trials.'),
    12: ('max', 'Packing density', '3D triangular integer lattice bases, scaled to unit balls',
         '32 proposals. A resamples the basis, B resamples one entry.',
         'Check triangular bounds and enumerate all coefficients capable of a shortest vector.',
         'Restricted lattices in a solved dimension. Increase dimension with a verified shortest-vector oracle.'),
    13: ('min', 'Cohn–Elkies density upper-bound functional',
         'Dimension 8, cubic in squared radius times a Gaussian',_GAUSS,
         'Check Fourier polynomial coefficients nonnegative and constant positive. Factored tail is nonpositive.',
         'Small two-parameter family in a solved dimension. Use richer auxiliary polynomials for a full test.'),
}


def run(i,seed):
    sense,objective,instance,moves,check,caveat = _META[i]
    if 2<=i<=6:
        values = _step(i,seed)
    elif i in (9,10):
        values = _needles(i,seed)
    elif i in (11,13):
        values = _gaussian(i,seed)
    else:
        values = {1:_kakeya,7:_basis,8:_kissing,12:_lattice}[i](seed)
    return dict(scope='direct',objective=objective,instance=instance,sense=sense,
                start=values[0],a=values[1],b=values[2],moves=moves,check=check,caveat=caveat)
