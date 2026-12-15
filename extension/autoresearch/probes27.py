"""Small paired experiments on AlphaEvolve problem IDs 27 through 40.

Original implementations of objectives from Georgiev, Gómez-Serrano, Tao &
Wagner, arXiv:2511.02864, §§6.27–6.40. No notebook execution. All reported
values are in native units. Numerical feasible constructions are exploratory.
"""
from itertools import combinations
from math import factorial, fsum, isqrt, log, prod, sqrt

import numpy as np
from numpy.polynomial import chebyshev
from scipy.spatial.distance import pdist, squareform


def _trial(seed, sense, score, initial, propose, budget, objective, instance,
           moves, check, caveat):
    """Use one initial state, deterministic independent proposal substreams."""
    streams = np.random.SeedSequence(seed).spawn(3)
    start = initial(np.random.default_rng(streams[0]))
    base = float(score(start))
    result = dict(scope="direct", sense=sense, start=base, objective=objective,
                  instance=instance, moves=f"{budget} proposals each. " + moves,
                  check=check, caveat=caveat)
    for k, branch in enumerate(("a", "b")):
        rng = np.random.default_rng(streams[1 + k])
        state, best = start, base
        for _ in range(budget):
            candidate = propose(state, rng, k)
            value = score(candidate)
            if value is None:  # #32 rejects unbalanced designs
                continue
            assert np.isfinite(value)
            if (value > best if sense == "max" else value < best):
                state, best = candidate, float(value)
        assert score(state) == best
        result[branch] = best
    assert score(start) == base
    return result


# The weighted floor sum for divisors of 60 is periodic when sum nu(d)/d
# vanishes. All its discontinuities occur at integers, so checking 60 integer
# arguments suffices, even though the original condition covers all real x>=1.
_DIVS = np.array([2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60])
_FLOORS = np.arange(1, 61)[:, None] // np.r_[1, _DIVS]


def _chebyshev_bound(c):
    # nu(d) = d*c[d] for d > 1
    w = np.r_[-c.sum(), c * _DIVS]
    assert int(w @ (60 // np.r_[1, _DIVS])) == 0
    floor_sum = _FLOORS @ w
    lam = int(floor_sum.max())
    if lam <= 0:
        return None
    return -fsum(int(v) * log(int(d)) for v, d in zip(c, _DIVS)) / lam


def _prime(seed):
    def proposal(c, rng, k):
        if not k:
            return -rng.integers(1, 9, size=len(c))
        y = c.copy()
        y[rng.integers(len(c))] += rng.choice([-1, 1]) * rng.integers(1, 8)
        return y

    return _trial(seed, "max", _chebyshev_bound, lambda r: -r.integers(1, 9, size=11),
                  proposal, 64, "Elementary lower bound A / lambda for C-minus",
                  "Integer weights supported on divisors of 60, scaled by max floor sum.",
                  "A redraws negative coefficients. B perturbs one signed coefficient.",
                  "Exact reciprocal cancellation and full integer period, positive lambda.",
                  "Logs evaluated numerically. A restricted lower-bound method for a solved theorem.")


def _peak(signs):
    # On z=exp(i theta), |p|^2 equals a Chebyshev series in x=cos(theta).
    assert np.isin(signs, [-1, 1]).all()
    n = len(signs)
    coeff = np.correlate(signs, signs, "full")[n-1:].astype(float)
    coeff[1:] *= 2
    roots = chebyshev.chebroots(chebyshev.chebder(coeff))
    interior = roots.real[(abs(roots.imag) < 1e-7) & (abs(roots.real) < 1)]
    peak = chebyshev.chebval(np.r_[-1, 1, interior], coeff).max()
    # Independent discrete lower check on the continuous maximum.
    assert peak + 1e-8 >= (abs(np.fft.rfft(signs, 2048))**2).max()
    return sqrt(peak / n)


def _golay(seed):
    def proposal(signs, rng, k):
        x = signs.copy()
        x[rng.choice(len(x), size=1 if k == 0 else 3, replace=False)] *= -1
        return x

    return _trial(seed, "min", _peak, lambda r: r.choice([-1, 1], size=16),
                  proposal, 48, "Peak modulus divided by sqrt(16), C-plus objective",
                  "Degree 15, binary signs. Normalization follows the statement.",
                  "A flips one coefficient. B flips three.",
                  "Sign check, endpoint and stationary evaluations, FFT lower check.",
                  "Roots use floating point. One finite C-plus instance leaves other metrics and asymptotics open.")


def _stack(seed):
    n = 16

    def score(fractions):
        x = np.r_[0., np.cumsum(fractions / (2 * np.arange(n, 0, -1)))]
        means = np.cumsum(x[:0:-1])[::-1] / np.arange(n, 0, -1) - 0.5
        assert np.all(np.diff(x) >= 0) and np.all(means < x[:-1])
        assert np.all(means[1:] > x[1:-1] - 1.)
        return x[-1]

    def proposal(x, rng, k):
        y = x.copy()
        j = rng.integers(n)
        y[j] = rng.uniform(y[j], 0.999) if k else rng.uniform(0, 0.999)
        return y

    return _trial(seed, "max", score, lambda r: r.uniform(0.1, 0.9, size=n),
                  proposal, 48, "Rightmost overhang of top block",
                  "16 unit blocks, each increment below its harmonic-stack limit.",
                  "A redraws an increment. B increases one towards its limit.",
                  "Ordered endpoints and all strict center-of-mass support inequalities.",
                  "Known harmonic supremum. Useful as a ceiling control.")


def _entropy_ratio(y):
    # Choose one integer pair per difference, with equal probabilities.
    m = (len(y) + 1) // 2
    x = y + np.arange(1-m, m)
    assert (np.minimum(x, y) >= 0).all() and (np.maximum(x, y) < m).all()
    assert len(set(x-y)) == len(y)

    def entropy(z):
        count = np.bincount(z)
        p = count[count > 0] / len(z)
        return -(p * np.log(p)).sum()

    return entropy(x-y+m) / max(map(entropy, (x, y, x+y)))


def _kakeya(seed):
    m = 9
    d = np.arange(1-m, m)
    lo, hi = np.maximum(-d, 0), np.minimum(m-d, m)

    def proposal(y, rng, k):
        z = y.copy()
        j = rng.choice(np.arange(1, len(y)-1), size=1 if k else 4, replace=False)
        z[j] = rng.integers(lo[j], hi[j])
        return z

    return _trial(seed, "max", _entropy_ratio, lambda r: r.integers(lo, hi),
                  proposal, 64, "H(X-Y) / max(H(X), H(Y), H(X+Y))",
                  "9x9 grid, uniform on 17 distinct differences, slopes 0, infinity, 1.",
                  "A relocates four atoms. B relocates one, preserving differences.",
                  "Grid bounds and difference injectivity. Entropies from exact counts.",
                  "Restricts the slope set and mass distribution. Entropies are numerical.")


def _sarkozy(seed):
    m = 65
    assert all(m % (x*x) for x in range(2, isqrt(m)+1))
    residues = {x*x % m for x in range(m)} - {0}

    def fill(rng, keep=()):
        result = list(keep)
        for x in rng.permutation(m).tolist():
            if x not in result and all((x-y) % m not in residues and
                                       (y-x) % m not in residues for y in result):
                result.append(x)
        return result

    def score(s):
        assert len(set(s)) == len(s) and min(s) >= 0 and max(s) < m
        assert {(x-y) % m for x in s for y in s}.isdisjoint(residues)
        return len(s)

    def proposal(s, rng, k):
        return fill(rng, rng.permutation(s).tolist()[2:] if k else ())

    return _trial(seed, "max", score, fill, proposal, 24,
                  "Size of subset with no nonzero square differences",
                  "Z/65Z, k=2 as in notebook verifier. Its prompt instead mentions cubes.",
                  "A restarts greedy inclusion. B removes two elements and refills.",
                  "Square-free modulus, unique residues and every ordered pair.",
                  "Fixed modulus and exponent. Larger moduli needed to test scaling.")


def _design_value(points):
    # Coordinates have denominator 7. Odd moments vanish in antipodal pairs.
    both = np.vstack([points, -points])
    assert len(np.unique(both, axis=0)) == len(both)
    assert (np.sum(both**2, axis=1) == 49).all()
    if len(points) and np.array_equal(3 * both.T @ both,
                                      49 * len(both) * np.eye(3, dtype=int)):
        return len(both)
    return None


def _design(seed):
    # Four diagonally reflected orthogonal frames; seek balanced subdesigns.
    basis = np.array([[6, -2, -3], [-2, 3, -6], [-3, -6, -2]])
    rays = np.vstack([basis * row for row in np.vstack([np.ones(3, int),
                                                       1 - 2*np.eye(3, dtype=int)])])

    def proposal(p, rng, k):
        if len(p) <= 3:
            return p
        if k:
            a = rng.integers(len(p))
            js = np.flatnonzero(p @ p[a] == 0)
            if len(js) < 2:
                return p
            drop = np.r_[a, rng.choice(js, 2, replace=False)]
        else:
            drop = rng.choice(len(p), 3, replace=False)
        return np.delete(p, drop, axis=0)

    return _trial(seed, "min", _design_value, lambda r: r.permutation(rays),
                  proposal, 32, "Number of points in a spherical 3-design on S²",
                  "Antipodal pairs from 12 fixed rays of denominator 7. Seed changes order.",
                  "A deletes three random pairs. B uses orthogonality to suggest deletions.",
                  "Unit norms, distinct points, odd moments by symmetry, exact second moments.",
                  "Small solved degree, possible rapid saturation. Higher degrees need more moments.")


def _sphere(seed, thomson):
    def normalize(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def score(x):
        assert np.max(np.abs(np.linalg.norm(x, axis=1) - 1)) < 1e-12
        d = pdist(x)
        assert np.min(d) > 1e-10
        return (1/d).sum() if thomson else d.min()

    def proposal(x, rng, k):
        y = x.copy()
        if k:
            i, j = np.unravel_index(np.argmax(np.triu(x @ x.T, 1) -
                                               2*np.tril(np.ones((len(x), len(x))))), (len(x), len(x)))
            a = rng.choice([i, j])
        else:
            a = rng.integers(len(x))
        y[a] = normalize(y[a] + rng.normal(size=3)*.23)
        return y

    return _trial(seed, "min" if thomson else "max", score,
                  lambda r: normalize(r.normal(size=(24, 3))), proposal, 96,
                  "Total Coulomb energy" if thomson else "Minimum chordal distance",
                  "24 points on the unit sphere S², floating point.",
                  "A jitters a random point. B jitters an endpoint of a closest pair.",
                  "Unit norms within 1e-12, all 276 pair distances positive.",
                  "Single size, numerical objective. Vary size and compare with gradient relaxation.")


def _cube_side(x):
    # Scale so every pair of axis-aligned cubes separates along some axis.
    d = pdist(x, metric="chebyshev").min()
    assert d > 0
    centers = (x - x.min(axis=0)) * (1+1e-12) / d + .5
    side = centers.max() + .5
    assert np.all(centers >= .5) and np.all(centers + .5 <= side)
    assert (np.abs(centers[:, None, :] - centers)[np.triu_indices(len(x), 1)]
            .max(axis=1) >= 1).all()
    return side


def _packing(seed, cubes):
    def radii(x):
        distances = squareform(pdist(x))
        np.fill_diagonal(distances, np.inf)
        r = np.minimum(np.minimum(x, 1-x).min(axis=1), distances.min(axis=1)/2)
        r *= 1-1e-12
        assert np.all(r > 0) and (r[:, None] <= np.minimum(x, 1-x)).all()
        assert np.all(r[:, None]+r <= distances)
        return r.sum()

    def proposal(x, rng, k):
        y = x.copy()
        if k:
            dist = squareform(pdist(x, metric="chebyshev" if cubes else "euclidean"))
            np.fill_diagonal(dist, np.inf)
            a = rng.choice(np.unravel_index(np.argmin(dist), dist.shape))
        else:
            a = rng.integers(len(x))
        trial = y[a] + rng.normal(size=x.shape[1])*.08
        y[a] = 1 - abs(trial % 2 - 1)
        return y

    return _trial(seed, "min" if cubes else "max", _cube_side if cubes else radii,
                  lambda r: r.random((11, 3) if cubes else (26, 2)), proposal, 96,
                  "Enclosing cube side" if cubes else "Sum of radii",
                  "11 axis-aligned unit cubes, centers rescaled." if cubes else
                  "26 disks in unit square. Radii from walls and half nearest separation.",
                  "A jitters random centers. B jitters a closest pair endpoint, reflecting at walls.",
                  "Containment and pair separation along at least one axis." if cubes else
                  "Positive radii, wall clearance and all pair sums versus distances.",
                  "Rotations missing. Axis-aligned packing cannot capture rotated optima." if cubes else
                  "Heuristic radii. Compare with optimal radii for fixed centers and test rectangles.")


def _turan(seed):
    n = 10
    edges = list(combinations(range(n), 3))
    # No edges within a class or using a repeated class. A tetrahedron
    # then requires four distinct classes creating four allowed triples.
    bad = [set(combinations(q, 3)) for q in combinations(range(n), 4)]
    conflicts = {edge: [q - {edge} for q in bad if edge in q] for edge in edges}

    def fill(rng, keep=()):
        s = set(keep)
        for j in rng.permutation(len(edges)):
            edge = edges[j]
            if not any(other <= s for other in conflicts[edge]):
                s.add(edge)
        return s

    def proposal(s, rng, k):
        if not k:
            return fill(rng)
        order = rng.permutation(len(s))
        keep = [e for i, e in enumerate(sorted(s)) if order[i] >= 15]
        return fill(rng, keep)

    def score(s):
        assert s.issubset(edges)
        assert not any(q <= s for q in bad)
        return 6 * len(s) / n**3

    return _trial(seed, "max", score, fill, proposal, 18,
                  "Limiting density of a balanced K4-free 3-graph blow-up",
                  "10 equal classes. Only triples in three distinct classes are admitted.",
                  "A rebuilds in random order. B drops 15 triples and greedily refills.",
                  "No tetrahedron among all 210 four-class subsets. Simple class triples only.",
                  "Richer constructions require repeated-class triples or optimized class weights.")


def _factorization(seed):
    n = 36
    factors = []
    f, p = factorial(n), 2
    while f > 1:
        while f % p == 0:
            factors.append(p)
            f //= p
        p += 1

    def greedy(rng):
        bins = [1]*n
        for factor in rng.permutation(factors).tolist():
            bins[bins.index(min(bins))] *= factor
        return bins

    def proposal(x, rng, k):
        if k == 0:
            return greedy(rng)
        y = x.copy()
        # Reshuffle two bins, usually touching one of the smallest.
        a = rng.choice([i for i, z in enumerate(y) if z == min(y)])
        b = rng.choice([j for j in range(n) if j != a])
        primes = [p for p in sorted(set(factors)) if y[b] % p == 0]
        if not primes:
            return y
        p = int(rng.choice(primes))
        multiples = [1] + [q for q in sorted(set(factors)) if y[a] % q == 0]
        q = int(rng.choice(multiples))
        y[a], y[b] = y[a] // q * p, y[b] // p * q
        return y

    def score(x):
        assert len(x) == n and min(x) >= 1 and prod(x) == factorial(n)
        return min(x)

    return _trial(seed, "max", score, greedy, proposal, 64,
                  "Smallest of 36 integer factors of 36!",
                  "36 bins built by assigning prime copies of 36!.",
                  "A reshuffles greedy prime order. B transfers or swaps primes at a minimum bin.",
                  "Positive integers, exact bin count and product equal to 36!.",
                  "Strict acceptance stalls at tied minima. Test larger N and lexicographic tie breaks.")


def _beat_average(counts):
    # Integer convolution counts independent draws on {0,...,7}.
    assert np.issubdtype(counts.dtype, np.integer)
    total = int(counts.sum())
    assert (counts >= 0).all() and total == 64
    ways = np.convolve(np.convolve(counts, counts), counts)
    assert ways.sum() == total**3
    hits = int(counts[1:] @ ways.cumsum()[2*np.arange(1, len(counts))-1])
    assert 0 <= hits <= total**4
    return hits / total**4


def _game(seed):
    def initial(rng):
        return rng.multinomial(64, np.full(8, 1/8))

    def proposal(x, rng, k):
        if k == 0:
            return initial(rng)
        y = x.copy()
        a, b = rng.choice(8, 2, replace=False)
        delta = min(x[a], rng.integers(1, 9))
        y[a] -= delta
        y[b] += delta
        return y

    return _trial(seed, "max", _beat_average, initial, proposal, 64,
                  "Probability that X1 + X2 + X3 < 2 X4",
                  "Four iid draws on {0,...,7}, atom masses in units of 1/64.",
                  "A redraws the mass vector. B transfers up to eight mass units.",
                  "Nonnegative integer masses, triple convolution total and strict threshold.",
                  "Fixed support. Test alternative support spacings and larger denominators.")


def _prefix(signs):
    """Longest valid prefix. Only progressions ending at the new term change."""
    assert np.isin(signs, [-1, 1]).all()
    for n in range(1, len(signs)+1):
        if any(n % d == 0 and abs(signs[d-1:n:d].sum()) > 2
               for d in range(1, n//3+1)):
            return n-1
    return len(signs)


def _discrepancy(seed):
    n = 120

    def initial(rng):
        return rng.choice([-1, 1], n)

    def proposal(x, rng, k):
        if k == 0:
            return initial(rng)
        y = x.copy()
        prefix = _prefix(x)
        # Keep a valid prefix up to a short random rollback, try another tail.
        j = rng.integers(max(0, prefix-5), prefix+1)
        y[j:] = rng.choice([-1, 1], n-j)
        return y

    def score(x):
        m = _prefix(x)
        assert all(np.abs(np.cumsum(x[d-1:m:d])).max() <= 2
                   for d in range(1, m+1))
        if m < len(x):
            assert any(abs(x[d-1:m+1:d].sum()) > 2 for d in range(1, m+2))
        return m

    return _trial(seed, "max", score, initial, proposal, 48,
                  "Longest prefix with homogeneous discrepancy at most two",
                  "Signs through N=120, no fractional near-miss bonus.",
                  "A redraws full sequences. B resamples suffixes after rollback of 0 to 5 signs.",
                  "All signs valid, every progression prefix checked, witness at first failure.",
                  "Horizon below known feasible lengths. Increase it for longer control experiments.")


def run(i, seed):
    workers = {27: _prime, 28: _golay, 29: _stack, 30: _kakeya, 31: _sarkozy,
               32: _design, 33: lambda s: _sphere(s, True), 34: lambda s: _sphere(s, False),
               35: lambda s: _packing(s, True), 36: lambda s: _packing(s, False),
               37: _turan, 38: _factorization, 39: _game, 40: _discrepancy}
    return workers[i](seed)
