"""Small independent workers for Georgiev et al., problems 55 to 67.

No notebook execution. 'direct' means a valid restricted construction for a
native objective, not equivalence of our procedure to the original experiment.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
import math
import random

import numpy as np
from scipy.special import sph_harm_y


def _trial(seed, draw, change, score, n, objective, instance, moves, check,
           caveat, sense="max", scope="direct"):
    """Compare independent restarts vs incumbent mutations, strict retention."""
    r = random.Random(int(seed))
    base = draw(r)
    first = score(base)
    values = []
    for proposal in [lambda x, rng: draw(rng), change]:
        rng = random.Random(r.getrandbits(64))
        cur, best = base, first
        for _ in range(n):
            nxt = proposal(cur, rng)
            val = score(nxt)
            assert math.isfinite(val)
            if val > best if sense == "max" else val < best:
                cur, best = nxt, val
        assert score(cur) == best
        values.append(best)
    return dict(scope=scope, objective=objective, instance=instance, sense=sense,
                start=first, a=values[0], b=values[1],
                moves=f"{n} proposals each. {moves}", check=check, caveat=caveat)


def _squares(seed):
    def draw(r):
        return r.sample(list(product(range(4, 197, 4), repeat=2)), 10)

    def change(x, r):
        j = r.randrange(len(x))
        y = list(x)
        if r.randrange(2):
            k = r.randrange(len(x))
            y[j], y[k] = y[k], y[j]
        else:
            p = tuple(max(4, min(196, t+4*r.randint(-3, 3))) for t in x[j])
            if p not in x:
                y[j] = p
        return y

    def score(x):
        radii = []
        for j, (a, b) in enumerate(x):
            # Leave room for the smallest possible square at later centers.
            limits = [max(abs(a-c), abs(b-d)) - (radii[k] if k < j else 1)
                      for k, (c, d) in enumerate(x) if k != j]
            radii.append(min(a, b, 200-a, 200-b, *limits))
        assert len(radii) == 10
        for j, ((a, b), u) in enumerate(zip(x, radii)):
            assert 1 <= u <= min(a, b, 200-a, 200-b)
            for (c, d), v in zip(x[:j], radii[:j]):
                assert abs(a-c) >= u+v or abs(b-d) >= u+v
        return sum(radii)/100

    return _trial(seed, draw, change, score, 60, "Sum of square side lengths",
                  "n=10 axis-aligned squares, integer coordinates scaled by 1/200",
                  "A redraws centers, B swaps growth order or shifts one center. Both greedily grow sides.",
                  "Check containment, positive lengths and separation on at least one axis for every pair.",
                  "Rotated squares need a separating-axis test.")


def _lines(seed):
    pool = list(product(range(8), repeat=2))

    def change(x, r):
        y = list(x)
        y[r.randrange(len(y))] = r.choice([p for p in pool if p not in y])
        return y

    def score(points):
        counts = {}
        assert len(set(points)) == len(points) == 32
        for (x, y), (u, v) in combinations(points, 2):
            a, b = v-y, x-u
            g = math.gcd(a, b) * (-1 if a < 0 or (a == 0 and b < 0) else 1)
            a, b = a//g, b//g
            key = a, b, a*x+b*y
            counts[key] = counts.get(key, 0)+1
        top = sorted(counts, key=counts.get, reverse=True)[:32]
        assert len(set(top)) == 32
        total = 0
        for a, b, c in top:
            n = sum(a*x+b*y == c for x, y in points)
            assert math.comb(n, 2) == counts[a, b, c]
            total += n
        return total

    return _trial(seed, lambda r: r.sample(pool, 32), change, score, 24,
                  "Point-line incidences", "32 points and 32 lines on an 8 by 8 lattice",
                  "A redraws the point set, B exchanges one point. Choose the richest distinct lines.",
                  "Canonical primitive line normals, unique points and lines, exact incidence vs pair counts.",
                  "Scale the pair enumeration or use structured lattices for larger instances.")


@lru_cache(maxsize=1)
def _basis():
    # Degree D=10. Fourier modes up to 40 integrate exactly at 41 azimuths.
    # The zero mode of each even power (2 or 4) is a polynomial in z of
    # degree at most 40, so 21 Gauss-Legendre nodes suffice in exact arithmetic.
    z, w = np.polynomial.legendre.leggauss(21)
    lat = np.arccos(z[:, None])
    lon = np.arange(41)*2*np.pi/41
    cols = []
    for m in range(11):
        h = sph_harm_y(10, m, lat, lon).reshape(-1) * math.sqrt(4*math.pi)
        if m == 0:
            cols.append(h.real)
        else:
            cols.extend([math.sqrt(2)*h.real, math.sqrt(2)*h.imag])
    basis, weights = np.column_stack(cols), np.repeat(w/82, 41)
    assert np.allclose(basis.T @ (basis*weights[:, None]), np.eye(21), atol=1e-10)
    return basis, weights


def _rudin(seed):
    b, w = _basis()

    def draw(r):
        return np.array([r.gauss(0, 1) for _ in range(21)])

    def score(x):
        y = b @ (x / np.linalg.norm(x))
        assert abs(w @ (y*y)-1) < 1e-10
        ratio = float(w @ (y**4))**.25
        assert ratio >= 1-1e-10
        return ratio

    # Each call reseeds the same initialization and proposal streams.
    def trial(sense, source):
        return _trial(seed, draw, lambda x, r: x+.18*draw(r), score, 40,
                      f"L4/L2 on the unit-measure sphere ({source} direction)",
                      "Real degree-10 spherical harmonics on S², 21 by 41 product quadrature",
                      "A samples independent Gaussian coefficients, B perturbs the incumbent.",
                      "Check basis orthonormality, unit L2 and L4 at least L2.",
                      "Page prints maximum. Notebook prompt and evaluator minimize. Both senses tested separately.",
                      sense)
    main = trial("max", "page")
    main["alternative"] = trial("min", "notebook")
    assert main["start"] == main["alternative"]["start"]
    return main


def _turn(p, q, r):
    return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])


def _hull(points):
    def chain(seq):
        stack = []
        for p in seq:
            while len(stack) > 1 and _turn(stack[-2], stack[-1], p) < 0:
                stack.pop()
            stack.append(p)
        return stack[:-1]
    ordered = sorted(points)
    return chain(ordered) + chain(reversed(ordered))


def _pentagon_free(x):
    assert len(set(x)) == len(x) and all(_turn(*t) for t in combinations(x, 3))
    bad = [frozenset(t) for t in combinations(x, 5) if len(_hull(t)) == 5]
    for n in range(len(x), 3, -1):
        for subset in combinations(x, n):
            keep = set(subset)
            if not any(pentagon <= keep for pentagon in bad):
                assert all(len(_hull(t)) < 5 for t in combinations(subset, 5))
                return n
    raise ValueError("require at least four points")


def _happy(seed):
    def append(x, r):
        while True:
            p = r.randrange(1001), r.randrange(1001)
            if p not in x and all(_turn(a, b, p) for a, b in combinations(x, 2)):
                return x+[p]

    def draw(r):
        x = []
        for _ in range(9):
            x = append(x, r)
        return x

    def change(x, r):
        j = r.randrange(9)
        return append(x[:j]+x[j+1:], r)

    return _trial(seed, draw, change, _pentagon_free, 18, "Size of largest subset with no convex pentagon",
                  "k=5, pool of 9 general-position points with coordinates scaled by 1/1000",
                  "A redraws the pool, B replaces one point. Both search subsets in descending size.",
                  "Check general position and all 126 integer five-point hulls. Recheck every quintuple in the winner.",
                  "A size-s witness gives C(5) at least s+1. The notebook instead counts convex pentagons.")


def _distance(p, q):
    return (p[0]-q[0])**2+(p[1]-q[1])**2


def _scalene(seed):
    def build(r, keep=()):
        points = list(keep)
        used = [{_distance(p, q) for q in points if q != p} for p in points]
        for t in r.sample(range(64**2), 160):
            p = divmod(t, 64)
            if p in points:
                continue
            ds = [_distance(p, q) for q in points]
            if len(set(ds)) < len(ds) or any(d in v for d, v in zip(ds, used)):
                continue
            for d, v in zip(ds, used):
                v.add(d)
            used.append(set(ds))
            points.append(p)
        return points

    def score(x):
        assert len(set(x)) == len(x)
        assert all(0 <= a < 64 for p in x for a in p)
        for p in x:
            assert len({_distance(p, q) for q in x if q != p}) == len(x)-1
        return len(x)

    return _trial(seed, build, lambda x, r: build(r, r.sample(x, 2*len(x)//3)), score, 16,
                  "Isosceles-free cardinality", "64 by 64 integer grid",
                  "A restarts, B retains two thirds. Each scans 160 random points greedily.",
                  "Check grid membership and unique squared distances per apex, including flat triangles.",
                  "Budget counts candidate points. The number of distance calculations varies.")


def _lift(p):
    return (*p, sum(t*t for t in p))


@lru_cache(maxsize=None)
def _quads(n):
    return np.array(list(combinations(range(n), 4)), dtype=np.int64)


def _legal(points, p):
    if len(points) < 4:
        return True
    # Subtracting p from every lifted row reduces 5 by 5 to 4 by 4.
    # Expansion by the first two rows uses six signed pairs of minors.
    rows = np.array(points, dtype=np.int64)-np.array(p, dtype=np.int64)
    a, b, c, d = rows[_quads(len(points))].transpose(1, 2, 0)
    det = ((a[0]*b[1]-a[1]*b[0])*(c[2]*d[3]-c[3]*d[2])
           -(a[0]*b[2]-a[2]*b[0])*(c[1]*d[3]-c[3]*d[1])
           +(a[0]*b[3]-a[3]*b[0])*(c[1]*d[2]-c[2]*d[1])
           +(a[1]*b[2]-a[2]*b[1])*(c[0]*d[3]-c[3]*d[0])
           -(a[1]*b[3]-a[3]*b[1])*(c[0]*d[2]-c[2]*d[0])
           +(a[2]*b[3]-a[3]*b[2])*(c[0]*d[1]-c[1]*d[0]))
    return bool(np.all(det != 0))


def _sphere(seed):
    pool = [_lift(p) for p in product(range(4), repeat=3)]

    def build(r, keep=()):
        x = list(keep)
        for p in r.sample(pool, len(pool)):
            if p not in x and _legal(x, p):
                x.append(p)
        return x

    def score(x):
        assert len(set(x)) == len(x) and all(p in pool for p in x)
        assert all(_legal(x[:j], p) for j, p in enumerate(x))
        return len(x)

    return _trial(seed, build, lambda x, r: build(r, r.sample(x, len(x)//2)), score, 7,
                  "No five coplanar or cospherical, cardinality", "4 by 4 by 4 integer grid",
                  "A restarts, B retains half. Both scan a shuffled full grid greedily.",
                  "Every lifted five-point determinant must be nonzero in integer arithmetic.",
                  "High-order determinant tests grow rapidly with cardinality.")


def _ring(seed):
    plus = np.array(list(product([True, False], repeat=8)))

    def draw(r):
        return [r.randint(0, 32) for _ in range(8)]

    def change(x, r):
        y = list(x)
        j = r.randrange(len(y))
        y[j] = max(0, min(32, y[j]+r.randint(-5, 5)))
        return y

    def score(x):
        u = np.array(x)
        v = 32-u
        assert np.all(u >= 0) and np.all(v >= 0) and np.all(u+v == 32)
        z = np.where(plus, v, -u)
        return int(abs(2*z.cumsum(1)-z.sum(1)[:, None]).max(1).min())/32

    return _trial(seed, draw, change, score, 64, "Minimum worst signed cut discrepancy",
                  "m=8, u+v=1 on a 1/32 grid, k=1 through m including the last cut",
                  "A redraws all pairs, B perturbs one split per iteration.",
                  "Validate splits then enumerate all 256 sign patterns and all cuts with integer numerators.",
                  "The page's full cut range includes the total sum. Notebook verification code omits k=m.")


def _sofa(seed, dim):
    """Motion certificates for restricted families, valid between all poses.

    Write the corner as x,y >= 0 with x <= 1 or y <= 1. At rotation t in
    [0, pi/2], the long and short axes are u=(cos t,-sin t) and v=(sin t,cos t).
    A sufficient condition to avoid the missing quadrant is v.p <= sin t+cos t.

    #62 Center a radius-r disk at (r,r), cut at v.(p-center) <= h.
    It stays in the first quadrant. Its support along v is <= r*(sin t+cos t)+h
    which suffices for h <= 1-r. At either endpoint it fits a unit arm.

    #63 Center a length-L width-w rectangle at ((L*cos t+w*sin t)/2,
    (L*sin t+w*cos t)/2). Its support along v is L*sin t*cos t + w.
    For q=sin t+cos t, L*(q^2-1)/2+w-q is convex on [1,sqrt(2)], so
    testing both endpoints suffices. Reflection gives the other handedness
    because the rectangle is symmetric. Straight translations connect endpoints.

    #64 Extrude the same rectangle by h<=1 in z. After the xy turn the
    long axis lies parallel to y. Translate along the middle arm, then turn
    the L by h rectangle in yz with the first width w along x. No twist is
    needed. With L <= 2.8, w,h <= 1 the extent is < 3, short of the next
    turn in the notebook corridor. All dimensions use integer hundredths.
    """
    def feasible(x):
        if dim == 62:
            r, h = x
            return 1 <= r <= 100 and 0 <= h <= min(r, 100-r)
        length, *widths = x
        return 1 <= length <= 280 and all(
            1 <= w <= 100 and (length+2*w)**2 <= 80000 for w in widths)

    def draw(r):
        while True:
            if dim == 62:
                a = r.randint(1, 100)
                return [a, r.randint(0, min(a, 100-a))]
            x = [r.randint(1, 280)] + [r.randint(1, 100) for _ in range(dim-62)]
            if feasible(x):
                return x

    def change(x, r):
        for _ in range(20):
            y = list(x)
            y[r.randrange(len(x))] += r.randint(-14, 14)
            if feasible(y):
                return y
        return x

    def score(x):
        assert feasible(x)
        if dim == 62:
            r, h = x
            return (r*r*(math.pi/2+math.asin(h/r))+h*math.sqrt(r*r-h*h))/10000
        return math.prod(x) / 100**len(x)

    metric, family, check = {
        62: ("Area through one turn", "Rotating clipped disk",
             "Integer r+h <= 100 in hundredths implies the support inequality at every angle."),
        63: ("Area through either handed turn", "Rotating rectangle symmetric under reflection",
             "Endpoint inequalities bound the support at all intermediate angles by convexity."),
        64: ("Volume through both perpendicular turns", "Rotating box, xy then yz in a unit square corridor",
             "Check support inequalities in each rotation plane, both cross widths and extent between turns.")
    }[dim]
    return _trial(seed, draw, change, score, 48, metric, family+" with dimensions on a 0.01 grid",
                  "A redraws dimensions, B changes one dimension. Both use an analytic path.",
                  check, "Restricted family only. General shapes require continuous collision and connectivity tests.")


def _tiles(seed):
    n = 11

    def change(x, r):
        y = list(x)
        i, j = r.sample(range(n), 2)
        y[i], y[j] = y[j], y[i]
        return y

    def score(holes):
        assert sorted(holes) == list(range(n))
        grid = [[0]*n for _ in range(n)]
        for row, col in enumerate(holes):
            grid[row][col] = -1
        rectangles = []
        for i, j in product(range(n), repeat=2):
            if grid[i][j]:
                continue
            width = n-j
            best = 0
            for k in range(i, n):
                for t in range(j, j+width):
                    if grid[k][t]:
                        width = t-j
                        break
                if not width:
                    break
                area = width*(k+1-i)
                if area > best:
                    best = area
                    rect = i, j, k+1, j+width
            assert best > 0
            rectangles.append(rect)
            for a, b in product(range(i, rect[2]), range(j, rect[3])):
                grid[a][b] = 1
        coverage = np.zeros((n, n), dtype=int)
        for a, b, c, d in rectangles:
            assert 0 <= a < c <= n and 0 <= b < d <= n
            coverage[a:c, b:d] += 1
        assert coverage.max() == 1
        assert np.all(coverage.sum(0) == n-1) and np.all(coverage.sum(1) == n-1)
        return len(rectangles)

    return _trial(seed, lambda r: r.sample(range(n), n), change, score, 40,
                  "Number of nonoverlapping rectangles", "11 by 11 board, one uncovered cell per row and column",
                  "A redraws hole permutations, B swaps two. Greedily cover from the first empty cell.",
                  "Reconstruct cell coverage and verify no overlaps, bounds, and exact row and column totals.",
                  "The greedy cover can miss better tilings for the same holes. The full 2025 board is untested.",
                  "min")


def _guess(seed):
    # Reduced curriculum. Candidates see only k point evaluations per function.
    r = random.Random(int(seed) ^ 78607)
    grid = np.linspace(-10, 10, 100)
    xs = np.array([0., 1., -1., 2., -2., 3.])

    def library(x):
        return [(np.sin(x), np.ones_like(x)), (np.cos(x), np.ones_like(x)),
                (3*np.sin(x)*np.cos(x), np.ones_like(x)), (np.exp(x), x)]

    def coefficients():
        return r.randint(-5, 5)

    hidden = []
    for _ in range(3):
        for degree in (1, 2, 3):
            c = [coefficients() for _ in range(degree+1)]
            hidden.append(lambda x, c=c: np.polynomial.polynomial.polyval(x, c))
        for j in range(4):
            c = coefficients()
            hidden.append(lambda x, j=j, c=c: library(x)[j][0]+library(x)[j][1]*c)

    # Precompute evaluation histories and held-out scoring grid, never hand
    # the scorer's hidden function handle or grid outputs to the prediction rule.
    observations = np.stack([f(xs) for f in hidden])
    targets = np.stack([f(grid) for f in hidden])

    def predict(values, active):
        k = len(values)
        x = xs[:k]
        if k >= 2:
            for j, (base, coeff) in enumerate(library(x)):
                if active[j]:
                    slope = (values[1]-base[1])/coeff[1]
                    if max(abs(base+slope*coeff-values)) < 1e-9:
                        b, a = library(grid)[j]
                        return b+slope*a
        # Interpolate polynomial through observations if no template matches.
        poly = np.polynomial.polynomial.polyfit(x, values, k-1)
        return np.polynomial.polynomial.polyval(grid, poly)

    def score(state):
        k, *active = state
        assert 1 <= k <= 6 and len(active) == 4
        guesses = np.stack([predict(row[:k], active) for row in observations])
        assert np.isfinite(guesses).all() and guesses.shape == targets.shape
        n = int((np.abs(guesses-targets).mean(1) < 1e-6).sum())
        return (1000*n-k*len(hidden))/len(hidden)

    def change(x, rng):
        y = list(x)
        j = rng.randrange(len(y))
        if j:
            y[j] ^= 1
        else:
            y[0] = rng.randint(1, 6)
        return y

    def draw(rng):
        return [rng.randint(1, 6)]+[rng.randrange(2) for _ in range(4)]

    return _trial(seed, draw, change, score, 10, "Mean reward per function, 1000 per match less query cost",
                  "21 fixed polynomial and transcendental games per seed, 1 to 6 point queries each",
                  "A redraws template masks and query counts, B mutates one setting.",
                  "Require finite guesses and mean absolute error below 1e-6 on 100 grid points. Charge one per query.",
                  "Development episodes reused across proposals. New tasks, stopping rules and the oracle arms remain untested.",
                  scope="proxy")


def _guards(seed):
    # Guard identities and prizes are independently uniformly permuted.
    # Every permitted question here asks whether one door holds a given prize.
    worlds = list(product(permutations((0, 100, 110)), permutations("ADG")))
    returns = np.array([prizes for prizes, guards in worlds])
    questions = list(product(range(3), (0, 100, 110)))
    answers = np.empty((2, len(questions), len(worlds)), dtype=int)
    for j, (door, prize) in enumerate(questions):
        for k, (prizes, guards) in enumerate(worlds):
            for i in (0, 1):
                honest = guards[i] == "A" or (guards[i] == "G" and door == 0)
                answers[i, j, k] = (prizes[door] == prize) == honest

    def score(x):
        q1, q2no, q2yes = x
        first = answers[0, q1]
        second = np.where(first, answers[1, q2yes], answers[1, q2no])
        leaf = 2*first+second
        assert len(leaf) == 36 and set(leaf) <= set(range(4))
        total = 0
        count = 0
        for j in range(4):
            pay = returns[leaf == j]
            # One fixed door per answer pair, even when the true prize varies.
            door = int(pay.sum(0).argmax())
            total += int(pay[:, door].sum())
            count += len(pay)
        assert count == 36 and 0 <= total <= 110*36
        return total/36

    def change(x, r):
        y = list(x)
        y[r.randrange(3)] = r.randrange(9)
        return y

    return _trial(seed, lambda r: [r.randrange(9) for _ in range(3)], change, score, 16,
                  "Expected payout in euros", "36 equiprobable worlds, question 1 to guard A, adaptive question 2 to B",
                  "A redraws three door-prize predicates, B changes one. Optimize a common door per answer pair.",
                  "Enumerate all prize and guard permutations and partition into four disjoint answer leaves.",
                  "Formal yes/no predicates only. Replaces the notebook placeholder with stated truth rules. No natural-language calls.")


def run(i, seed):
    if 62 <= i <= 64:
        return _sofa(seed, i)
    return {55: _squares, 56: _lines, 57: _rudin, 58: _happy, 59: _scalene,
            60: _sphere, 61: _ring, 65: _tiles, 66: _guess, 67: _guards}[i](seed)
