"""Independent finite searches for AlphaEvolve repository tasks 41 through 54.

Objectives follow the linked HTML statements and Georgiev et al. (2511.02864,
sections 24–34), except where explicitly marked. No notebook code is executed.
For a paired start each tactic retains its own best *feasible* candidate.
"""
import itertools as it
import math
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform


N = 24


def _trial(seed, init, propose, evaluate, *, scope="direct", sense, objective,
           instance, moves, check, caveat):
    s, a, b = (np.random.default_rng(r) for r in np.random.SeedSequence(seed).spawn(3))
    x0 = init(s)
    y0 = float(evaluate(x0))
    assert np.isfinite(y0)
    stats = dict(scope=scope, sense=sense, objective=objective, instance=instance,
                 moves=f"{N} proposals each. {moves}", check=check, caveat=caveat,
                 start=y0)
    for tactic, rng in zip("ab", (a, b)):
        x, y = x0, y0
        for _ in range(N):
            candidate = propose(rng, x, tactic)
            val = float(evaluate(candidate))
            assert np.isfinite(val)
            if (val < y if sense == "min" else val > y):
                x, y = candidate, val
        assert math.isclose(evaluate(x), y, abs_tol=1e-12)
        stats[tactic] = y
    assert math.isclose(evaluate(x0), y0, abs_tol=1e-12)
    return stats


def _unit(p):
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def _polytope(x):
    assert np.allclose(np.linalg.norm(x, axis=1), 1)
    h = ConvexHull(x)
    assert len(h.vertices) == len(x)
    # The origin need not be inside the hull. Its centroid is interior.
    v = np.abs(np.linalg.det(x[h.simplices] - x.mean(axis=0))).sum() / 6
    assert 0 < v < 4 * math.pi / 3 and math.isclose(v, h.volume, rel_tol=1e-9)
    return v


def _replace_row(r, x, t):
    p = x.copy()
    j = r.integers(len(x))
    d = r.normal(size=x[j].shape)
    p[j] = d if t == 'a' else x[j] + .16 * d
    return p


def _sum_metric(i, a):
    assert len(set(a)) == len(a) > 1 and min(a) >= 0
    if i == 45:
        assert len(a) == math.isqrt(101) and max(a) < 101
        return max(len({(x+y) % 101 for x in a for y in a}),
                   len({x*y % 101 for x in a for y in a}))
    s = len({x+y for x in a for y in a})
    d = len({x-y for x in a for y in a})
    assert s >= 2 * len(a)-1 and d >= 2 * len(a)-1
    if i == 42:
        return math.log(s/len(a))/math.log(d/len(a))
    if i == 43:
        return math.log(d)/math.log(s)
    assert i == 44 and min(a) == 0 and d <= 2 * max(a)+1
    return 1 + math.log(d/s)/math.log(2 * max(a)+1)


def _sum_trial(i, seed):
    upper, size = (101, 10) if i == 45 else (32, 9)
    def init(r):
        a = sorted(map(int, r.choice(upper, size, replace=False)))
        return a if i == 45 else [v - a[0] for v in a]

    def propose(r, x, t):
        if t == 'a':
            return init(r)
        y = x.copy()
        available = sorted(set(range(upper)).difference(x))
        y[r.integers(int(i != 45), len(y))] = int(r.choice(available))
        return sorted(y)

    metric, caveat = {
        42: ("log(|A+A|/|A|) / log(|A-A|/|A|)", "Small sets only. No size bonus from the notebook."),
        43: ("log |A-A| / log |A+A|", "Small sets only. No size bonus from the notebook."),
        44: ("1 + log(|U-U|/|U+U|) / log(2 max U + 1)",
             "Tests the sufficient lower-bound construction in Eq. 6.15, not the general asymptotic optimization."),
        45: ("max(|A+A|, |A·A|) over F101", "One small prime field. Check larger primes separately.")
    }[i]
    return _trial(seed, init, propose, lambda x: _sum_metric(i, x),
                  scope="proxy" if i == 44 else "direct",
                  sense="min" if i == 45 else "max", objective=metric,
                  instance="10 distinct residues modulo 101" if i == 45 else "9 integers in [0,31] including 0",
                  moves="A redraws the set. B exchanges one member.",
                  check=("Distinct in-field residues and floor(sqrt(p)) cardinality, exact modular counts."
                         if i == 45 else "Distinct nonnegative integers, exact set counts and cardinality inequalities."),
                  caveat=caveat)


def _graph(n, edges):
    m = np.zeros((n, n), dtype=np.int64)
    for u, v in edges:
        assert 0 <= u < v < n and m[u, v] == 0
        m[u, v] = m[v, u] = 1
    return m


def _triangles(edges):
    # Blow every vertex up into an independent set of the same size.
    n = 15
    assert len(edges) == 70
    m = _graph(n, edges)
    t = sum(m[a,b] * m[b,c] * m[c,a] for a,b,c in it.combinations(range(n), 3))
    assert np.trace(m @ m @ m) == 6*t and m.sum() == 140
    return 6*t/n**3


def _graph_trial(seed):
    domain = tuple(it.combinations(range(15), 2))
    def init(r):
        return {domain[j] for j in r.choice(len(domain), 70, replace=False)}

    def propose(r, x, t):
        if t == 'a':
            return init(r)
        return (x - {sorted(x)[r.integers(70)]}) | {sorted(set(domain)-x)[r.integers(35)]}

    return _trial(seed, init, propose, _triangles, sense="min",
                  objective="Limiting triangle density 6T/15³ at edge density 140/225",
                  instance="Equal independent blow-ups of 15-vertex graphs with 70 edges",
                  moves="A redraws all edges. B exchanges one edge with a non-edge.",
                  check="Simple graph, fixed edge count, triangle enumeration equals trace(A³)/6.",
                  caveat="One realizable limiting density. Does not fit the full density curve.")


_WORDS = np.array(list(it.product(range(4), repeat=4))).T
_DISTINCT = np.all(np.diff(np.sort(_WORDS, axis=0), axis=0) > 0, axis=0)


def _matrix_score(x):
    assert x.shape == (4, 3, 3)
    a = x @ x.transpose(0, 2, 1)
    assert np.linalg.eigvalsh(a).min() > -1e-10
    v = a[_WORDS[0]]
    for j in _WORDS[1:]:
        v = v @ a[j]
    norms = np.linalg.svd(v, compute_uv=False).sum(axis=-1)
    assert len(norms) == 256 and _DISTINCT.sum() == 24
    den = norms[_DISTINCT].mean()
    assert den > 0
    return norms.mean() / den


@lru_cache(None)
def _triples(n):
    return np.array(list(it.combinations(range(n), 3))).T


def _planar(i, p):
    assert p.shape == ({48: 11, 49: 13, 50: 16}[i], 2)
    assert ((0 <= p) & (p <= 1)).all()
    d = pdist(p)
    assert d.min() > 0
    if i == 50:
        return d.max()/d.min()
    u, v, w = _triples(len(p))
    a, b = p[v]-p[u], p[w]-p[u]
    det = abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
    assert len(det) == math.comb(len(p), 3)
    if i == 48:
        assert p.sum(axis=1).max() <= 1+1e-12
        return det.min()  # area of the reference right triangle is 1/2
    h = ConvexHull(p)
    x, y = p[h.vertices].T
    twice = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1))
    assert twice > 0 and math.isclose(twice, 2*h.volume, rel_tol=1e-9)
    return det.min() / twice


def _planar_trial(i, seed):
    def fold(p):
        if i == 48:
            idx = p.sum(axis=-1) > 1
            p[idx] = 1 - p[idx]
        return p

    def init(r):
        return fold(r.random(({48:11, 49:13, 50:16}[i], 2)))

    def propose(r, x, t):
        y = x.copy()
        j = r.integers(len(y))
        if t == 'a':
            y[j] = r.random(2)
        else:
            y[j] = np.abs((y[j] + r.normal(0, .035, 2) + 1) % 2 - 1)
        return fold(y)

    return _trial(seed, init, propose, lambda x: _planar(i, x),
                  sense="min" if i == 50 else "max",
                  objective={48:"Minimum triangle area / fixed triangle area",
                             49:"Minimum triangle area / convex hull area",
                             50:"Largest / smallest pair distance"}[i],
                  instance={48:"11 points in x,y≥0, x+y≤1. Ratios invariant under affine maps.",
                            49:"13 points in the plane, parameterized in the unit square",
                            50:"16 planar points, parameterized in the unit square"}[i],
                  moves="A relocates one point uniformly. B jitters one with reflected Gaussian noise (σ=0.035).",
                  check={48:"Distinct in-domain points and all 165 triple determinants.",
                         49:"Distinct points, all 286 triples, hull area checked by shoelace.",
                         50:"Distinct points in domain and all 120 pair distances."}[i],
                  caveat="Numerical screening on one configuration size. Verify finalists with exact coordinates.")


def _cycle_count(n, edges):
    """Count simple undirected cycles of length 4 and 8 for n <= 15."""
    m = _graph(n, edges)
    assert 4 <= n < 16 and min(m.sum(axis=1)) >= 3
    adj = [set(map(int, np.flatnonzero(row))) for row in m]
    def visit(start, last, seen):
        found = int(len(seen) in (4, 8) and start in adj[last])
        if len(seen) < 8:
            for j in adj[last] - seen:
                if j > start:
                    found += visit(start, j, seen | {j})
        return found
    total = sum(visit(j, j, {j}) for j in range(n))
    assert total % 2 == 0
    return total//2


def _cycles_trial(seed):
    edges = {tuple(sorted((j, (j+1) % 10))) for j in range(10)}
    edges |= {(j, j+5) for j in range(5)}

    def switch(r, x):
        # Find a legal double-edge swap preserving every degree.
        pairs = list(it.combinations(sorted(x), 2))
        for k in r.permutation(len(pairs)):
            (a,b), (c,d) = pairs[k]
            if len({a,b,c,d}) != 4:
                continue
            if r.integers(2):
                c, d = d, c
            s = {tuple(sorted((a,c))), tuple(sorted((b,d)))}
            if s.isdisjoint(x):
                return (x - set(pairs[k])) | s
        return x

    def scramble(r):
        z = edges
        for _ in range(6):
            z = switch(r, z)
        return z

    return _trial(seed, scramble, lambda r,x,t: scramble(r) if t == 'a' else switch(r,x),
                  lambda e: _cycle_count(10, e), sense="min", scope="proxy",
                  objective="Count of simple cycles of lengths 4 and 8",
                  instance="Simple cubic graphs on 10 vertices",
                  moves="A shuffles a seed graph with six edge swaps. B makes one swap from the incumbent.",
                  check="Minimum degree ≥3, simple edges, DFS anchored at least vertex with both orientations.",
                  caveat="Zero would test the conjecture directly. A positive count only scores proximity on tiny graphs.")


def _squarefree(n):
    return all(n % (d*d) != 0 for d in range(2, math.isqrt(n)+1))


@lru_cache(None)
def _clique_options(want):
    table = np.ones(120**2 + 2, dtype=bool)
    for d in range(2,121):
        table[::d*d] = False
    ids = np.arange(1,121)
    allowed = table[np.outer(ids, ids)+1] == want
    good = ids[allowed.diagonal()]
    return tuple(int(v) for v in good), allowed


def _squarefree_trial(seed, want):
    ids, ok = _clique_options(want)
    def fill(r, fixed=()):
        out = list(fixed)
        for u in r.permutation(ids):
            if u not in out and all(ok[u-1, v-1] for v in out):
                out.append(int(u))
        return out

    def propose(r, x, t):
        return fill(r, () if t == 'a' else r.permutation(x)[len(x)//2:].tolist())

    def validate(x):
        assert len(set(x)) == len(x) and 1 <= min(x) <= max(x) <= 120
        assert all(_squarefree(u*v+1) == want for u,v in it.combinations_with_replacement(x, 2))
        return len(x)
    return _trial(seed, fill, propose, validate, sense="max",
                  objective="Largest set with every ab+1 "+("square-free" if want else "non-square-free"),
                  instance="Subset of 1..120 including diagonal pair tests",
                  moves="A greedy restart. B retains half and greedily refills.",
                  check="Pair sieve independently checked by trial division for all members including self-pairs.",
                  caveat="ID 52 HTML asks square-free. Paper §32 asks the opposite. Notebook penalizes square-free gcds modulo M. Keep all three distinct.")


def _notebook_squarefree(seed):
    """The linked notebook's actual one-count-per-unordered-pair score."""
    def score(x):
        assert len(set(x)) == len(x) and all(0 <= j < 625 for j in x)
        # For M=5^4, gcd(ab+1,M) is square-free iff 25 does not divide ab+1.
        pairs = list(it.combinations_with_replacement(x, 2))
        penalty = sum((a*b+1) % 25 != 0 for a,b in pairs)
        assert penalty == sum(_squarefree(math.gcd(a*b+1,625)) for a,b in pairs)
        return (len(x) - penalty)/625

    def init(r):
        return sorted(map(int, r.choice(625, 8, replace=False)))

    def proposal(r, x, t):
        if t == 'a':
            return sorted(map(int, r.choice(625, int(r.integers(1, 10)), replace=False)))
        z = set(x)
        if len(z) > 1 and r.random() < .5:
            z.remove(int(r.choice(x)))
        else:
            z.add(int(r.integers(625)))
        return sorted(z)

    return _trial(seed, init, proposal, score, sense="max", scope="proxy",
                  objective="(set size − square-free gcd pairs) / 625",
                  instance="Modulo 625, unordered pairs including self-pairs per notebook code",
                  moves="A random sets of 1–9 residues. B deletes or adds one residue.",
                  check="Check gcd square-freeness independently via divisibility by 25.",
                  caveat="Reimplements notebook variant. Nonpositive scores do not certify feasibility.")


def _polygon(x):
    angles, radii = x.T
    pts = radii[:,None]*np.stack([np.cos(angles), np.sin(angles)], axis=1)
    h = ConvexHull(pts)
    assert len(h.vertices) == len(angles)
    d = squareform(pdist(pts))
    side = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
    assert side.min() > .05 and (np.diff(angles)>0).all()
    rows = np.sort(d, axis=1)[:,1:]
    err = (rows[:,3:]-rows[:,:-3]).min(axis=1)
    return err.max()*d.max()/side.min()**2


def _cylinder_loss(x):
    p, v = x[:,0], _unit(x[:,1])
    assert len(x) == 7 and np.isfinite(v).all()
    i,j = np.triu_indices(7, k=1)
    a,b = v[i], v[j]
    diff = p[j]-p[i]
    normal = np.cross(a,b)
    sep = np.linalg.norm(normal,axis=1)
    if min(sep) < .01:
        return None
    distances = np.abs((diff*normal).sum(axis=1))/sep
    # Find closest points via normal equations and check distance independently.
    ab = (a*b).sum(axis=1)
    ca, cb = (diff*a).sum(axis=1), (diff*b).sum(axis=1)
    left = p[i] + (((ca - ab*cb)/(1-ab**2))[:,None])*a
    right = p[j] + (((ab*ca - cb)/(1-ab**2))[:,None])*b
    if np.abs((left+right)/2).max() > 100:
        return None
    assert np.allclose(np.linalg.norm(left-right, axis=1), distances, atol=1e-8,rtol=1e-8)
    return np.sum((distances - 2)**2)


def run(i, seed):
    if i == 41:
        return _trial(seed, lambda r: _unit(r.normal(size=(10,3))),
                      lambda r,x,t: _unit(_replace_row(r,x,t)), _polytope, sense="max",
                      objective="Volume of convex hull on unit sphere", instance="10 vertices in three dimensions",
                      moves="A redraws one direction. B jitters one direction and normalizes.",
                      check="Unit vectors, all points extreme, hull volume equals tetrahedra about centroid.",
                      caveat="Continuous candidate values computed numerically. No global optimum certificate.")
    if 42 <= i <= 45:
        return _sum_trial(i, seed)
    if i == 46:
        return _graph_trial(seed)
    if i == 47:
        return _trial(seed, lambda r: r.normal(size=(4,3,3)), _replace_row, _matrix_score, sense="min",
                      objective="Mean product nuclear norm ratio, all / distinct",
                      instance="n=m=4, d=3, real PSD factors. Native ratio rather than notebook difference.",
                      moves="A replaces one Gram factor. B adds Gaussian noise to one factor.",
                      check="PSD eigenvalues, all 256 words, 24 permutations and positive denominator.",
                      caveat="One norm and matrix dimension. Requires independent high-precision evaluation.")
    if 48 <= i <= 50:
        return _planar_trial(i, seed)
    if i == 51:
        return _cycles_trial(seed)
    if i == 52:
        main = _squarefree_trial(seed, True)
        main["alternative"] = _squarefree_trial(seed, False)
        main["notebook"] = _notebook_squarefree(seed)
        return main
    if i == 53:
        gap = math.pi/5
        def init(r):
            angle = gap*(np.arange(10)+r.uniform(-.15,.15,10))
            return np.column_stack([angle, r.uniform(.97, 1.03, 10)])

        def propose(r, x, t):
            if t == 'a':
                return init(r)
            j = r.integers(10)
            z = x.copy()
            z[j] = init(r)[j]
            return z
        return _trial(seed, init, propose, _polygon, sense="min", scope="proxy",
                      objective="Worst vertex four-distance range × diameter / shortest side²",
                      instance="10 vertices with radii 0.97–1.03, one per narrow angular sector",
                      moves="A redraws all vertices. B redraws one vertex.",
                      check="All points extreme, separated, ordered and evaluated at every vertex.",
                      caveat="The notebook residual is a proxy. Broaden the sampled polygon family and verify equalities exactly.")
    if i == 54:
        def init(r):
            for _ in range(100):
                z = r.normal(size=(7,2,3))
                if _cylinder_loss(z) is not None:
                    return z
            raise ValueError('Could not initialize axis directions')

        def propose(r, x, t):
            y = _replace_row(r,x,t)
            return y if _cylinder_loss(y) is not None else x
        return _trial(seed, init, propose, _cylinder_loss, sense="min", scope="proxy",
                      objective="Sum of squared axis-distance deviations from 2",
                      instance="Seven lines in 3D. Reject near-parallel pairs or contact midpoints outside ±100.",
                      moves="A redraws one axis. B jitters one axis. Invalid proposals consume budget.",
                      check="All 21 distances checked by cross products and independent closest-point solves.",
                      caveat="Approximate residuals permit overlaps. An exact tangency proof is separate.")
    raise ValueError('Outside ID range 41–54')
