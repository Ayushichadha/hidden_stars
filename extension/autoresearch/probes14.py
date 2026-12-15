"""Local probes for Georgiev et al., Mathematical exploration and discovery at
scale (arXiv:2511.02864), problems 6.14–6.26. No external code execution.

The probes score the displayed mathematical objectives, or finite witnesses
for those objectives. Notebook-only anti-triviality penalties are omitted.
All scores are floating point. None are certificates for sharp constants.
"""
from itertools import product
import numpy as np


def _gram():
    # g(x) = sum_j c_j exp(-(1+3j)x^2). Closed-form derivative inner products.
    a = 1. + 3 * np.arange(4)
    s = a[:, None] + a
    t = a[:, None] * a / s
    m = np.sqrt(np.pi / s)
    return np.stack([m, 2*t*m, 12*t*t*m])


def _fourier():
    # f = g^3. Frequencies exp(-a x^2) present have a=3,6,...,30.
    # With transform exp(-2 pi i x xi), the integral of four transformed
    # Gaussians is pi^(3/2) / sqrt(product(a) * sum(1/a)).
    a = 3. * np.arange(1, 11)
    p = (a[:, None] * a).ravel()
    s = (1/a[:, None] + 1/a).ravel()
    return np.pi**1.5 / np.sqrt(p[:, None]*p * (s[:, None]+s))


GRAM = _gram()
FOURIER = _fourier()


def _fourth(c):
    h = np.convolve(c, c)
    return np.convolve(h, h) @ np.sqrt(np.pi / (4 + 3*np.arange(13)))


def _spectrum(c):
    h = np.convolve(np.convolve(c, c), c)
    return np.outer(h, h).ravel()


def _classical(i, c):
    """Return norm quotients for positive mixtures, supplied as coefficients."""
    assert np.all(c >= 0)
    g = c[:4]
    n0, n1, n2 = g @ GRAM @ g
    assert min(n0, n1, n2) > 0
    if i == 15:
        value = np.sqrt(n1) / (n0 * n2)**.25
        assert 0 < value <= 1 + 1e-10
    elif i == 16:
        value = _fourth(g)**4 / (n0**6 * n1**2)
        assert 0 < value <= 1/9 + 1e-10
    else:
        v = _spectrum(g)
        sharp = ((4/3)**.75 / 4**.25)**.5
        if i == 14:
            value = (v @ FOURIER @ v)**.25 / _fourth(g)**.75
            assert 0 < value <= sharp + 1e-10
        else:
            # Plancherel gives ||f*h||_2 = ||F(f) F(h)||_2.
            assert i == 17
            k = c[4:]
            assert _fourth(k) > 0
            value = np.sqrt(v @ FOURIER @ _spectrum(k)) / (_fourth(g)*_fourth(k))**.75
            assert 0 < value <= sharp**2 + 1e-10
    return value


def _maximal(y, k):
    """Equivalent interval union formulation in the paper, problem 6.18."""
    assert np.all(np.diff(y) > 0) and np.all(k > 0)
    prefix = np.r_[0., np.cumsum(k)]
    intervals = []
    for i in range(len(k)):
        for j in range(i, len(k)):
            r = prefix[j+1] - prefix[i]
            lo, hi = y[j] - r, y[i] + r
            if hi > lo:
                intervals.append((lo, hi))
    total, end = 0., -np.inf
    for lo, hi in sorted(intervals):
        total += max(0., hi - max(lo, end))
        end = max(end, hi)
    value = total / (2 * k.sum())
    assert 0 < value <= (11 + np.sqrt(61))/12 + 1e-10
    return value


def _oval(c, order=12):
    # kappa(s)=1+sum c_j cos(2j s). Positivity and half-turn periodicity
    # give a convex embedded curve. Tangents at s and s+pi cancel.
    assert np.abs(c).sum() < 1
    n = 2*len(c)
    spectrum = np.zeros(2*n+1)
    spectrum[n] = 1.
    for j, a in enumerate(c, 1):
        spectrum[n+2*j] = spectrum[n-2*j] = a/2
    potential = np.convolve(spectrum, spectrum)
    modes = np.arange(-order, order+1)
    pad = 2*order
    v = np.pad(potential, pad)
    h = np.diag(modes**2) + v[pad + 2*n + modes[:, None] - modes]
    assert np.allclose(h, h.T, rtol=0, atol=1e-13)
    val = np.linalg.eigvalsh(h)[0]
    assert (1-np.abs(c).sum())**2 - 1e-10 <= val <= potential[2*n] + 1e-10
    return val


def _critical(z):
    p = np.poly(z)
    d = np.polyder(p)
    w = np.roots(d)
    # Backward residual in the derivative polynomial. This cannot bound
    # the forward error for clustered roots.
    assert len(w) == len(z)-1 and np.isfinite(w).all()
    scale = np.polyval(abs(d), abs(w))
    assert np.all(abs(np.polyval(d, w)) <= 1e-9 * np.maximum(1., scale))
    return p, d, w


GRID = np.linspace(-2, 2, 10)
SMALE = (GRID[:, None]+1j*GRID).ravel()
PAIRS = np.triu_indices(15, k=1)


def _polynomial(i, x):
    z = x[:15] + 1j*x[15:]
    if i in (20, 21):
        z = z / np.maximum(1., abs(z))
        assert np.max(abs(z)) <= 1 + 1e-13
    elif i == 22:
        z = z / np.mean(abs(z))
        assert abs(np.mean(abs(z))-1) < 1e-13
    elif i == 24:
        z = z - z.mean()
        assert abs(z.sum()) < 1e-10
    p, d, w = _critical(z)
    if i in (20, 22):
        return abs(z[:, None]-w).min(axis=1).max()
    if i == 21:
        # Each candidate is a convex combination of an ordered pair.
        a, b = PAIRS
        pts = np.r_[(2*z[a]+z[b])/3, (z[a]+2*z[b])/3]
        assert np.max(abs(pts)) <= 1 + 1e-13
        return abs(pts[:, None]-w).min(axis=1).max()
    if i == 23:
        dp = np.polyval(d, SMALE)
        domain = (abs(dp)>1e-9) & (abs(SMALE[:, None]-w).min(axis=1)>1e-8)
        q = SMALE[domain, None]
        assert len(q)
        secants = (np.polyval(p, q) - np.polyval(p, w)) / (q - w)
        return (abs(secants).min(axis=1)/abs(dp[domain])).max()
    assert i == 24
    # A single polynomial excludes a triangle in the unit parameter square
    # below the line A*alpha+B*beta=L, with intercepts L/A and L/B.
    a = np.sum(abs(z)**4)
    b = np.sum(abs(z)**2)**2
    lhs = np.sum(abs(w)**4)
    assert 0 <= lhs <= a <= b and a > 0
    return .5 * (lhs/a) * (lhs/b)


def _crouzeix(param):
    # Numerical range of the 3x3 weighted shift is a disk. Unitary diagonal
    # phase rotations turn A into exp(it) A. The support is lambda_max(Re A).
    a, b, c0, c1, c2 = param
    assert min(a, b) > 0 and min(c0, c1, c2) >= 0
    mat = np.diag([a, b], k=1)
    radius = np.hypot(a, b) / 2
    assert abs(np.linalg.eigvalsh((mat+mat.T)/2)[-1] - radius) < 1e-10
    # Nonnegative coefficients attain the triangle bound at positive radius.
    p = c0*np.eye(3) + c1*mat + c2*(mat @ mat)
    den = c0 + c1*radius + c2*radius**2
    assert den > 0
    return np.linalg.norm(p, 2) / den


LEFT = np.array(list(product(range(2), repeat=5)))
# Right vertex j is missing edges to j and j+1 (indices modulo five).
NEIGHBORS = (np.arange(5)[:, None] + [2, 3, 4]) % 5


def _density(w):
    assert w.shape == (2, 2) and np.array_equal(w, w.T)
    assert 0 < w.min() and w.max() < 1
    # Enumerate the left labels and sum over each independent right label.
    factors = w[LEFT[:, NEIGHBORS]].prod(axis=2).mean(axis=2)
    val = factors.prod(axis=1).mean()
    assert 0 < val < 1
    return val


def _sidorenko(x):
    # A 30x30 weighted matrix with two equal blocks of 15 vertices each.
    a, b, c = x
    w = np.array([[a, b], [b, c]])
    w = .5 + .235 * (w - w.mean()) / w.std()
    assert abs(w.mean()-.5)<1e-12 and abs(w.std()-.235)<1e-12
    return w.mean()**15 / _density(w) - 1


def _metric(i, x):
    if i <= 17:
        return _classical(i, np.exp(x))
    if i == 18:
        return _maximal(np.r_[0., np.cumsum(2.8*np.exp(.32*x[:7]))], np.exp(.28*x[7:]))
    if i == 19:
        return _oval(.95*x / (1+abs(x).sum()))
    if i <= 24:
        return _polynomial(i, x)
    if i == 25:
        return _crouzeix(np.exp(x))
    if i == 26:
        return _sidorenko(x)
    raise ValueError(i)


_CLASS_CHECK = "Gaussian moment formulas, positive norms and known analytical upper bound"
_ROOT_CHECK = "Degree and scaled derivative residuals"
_ROOT_WARN = "No notebook family penalties. Recheck clustered roots at high precision."
_QUAL = {
    14: ("Fourier L4 to L4/3 ratio", "p = 4/3, cube of a positive four-Gaussian mixture",
         _CLASS_CHECK, "Known Gaussian optimum. Vary the shape family and exponent."),
    15: ("First derivative interpolation ratio", "j = 1, m = 2, p = q = r = 2, theta = 1/2, four Gaussians",
         _CLASS_CHECK, "This general case differs from the special case tested by the paper. Try oscillatory functions."),
    16: ("Gagliardo–Nirenberg Q at p = 4", "Positive four-Gaussian mixture, p = 4",
         _CLASS_CHECK, "Known sharp value 1/9. Add a hyperbolic secant control."),
    17: ("Young convolution norm ratio", "p = q = 4/3, r = 2, cubes of two four-Gaussian mixtures",
         _CLASS_CHECK, "Known sharp Gaussian solution. Vary widths and exponents independently."),
    18: ("Interval union length divided by twice total mass", "Eight ordered atoms, equivalent formulation in paper §6.18",
         "Ordered support, positive masses and sharp weak-type bound", "Test more atom counts and generalization across sizes."),
    19: ("Least Rayleigh–Ritz eigenvalue", "Positive curvature with four even harmonics and 25 Fourier modes",
         "Positive curvature, symmetric operator and variational bounds", "A finite trial space gives an upper estimate. Check convergence with more modes."),
    20: ("Worst root distance to closest critical point", "Degree 15 in unit disk",
         _ROOT_CHECK + ", disk inclusion", _ROOT_WARN),
    21: ("Worst sampled barycenter distance to critical set", "Degree 15, ordered root pairs with weights 2/3 and 1/3",
         _ROOT_CHECK + ", roots and barycenters in disk", "Extend to all convex weights. " + _ROOT_WARN),
    22: ("Worst root distance to closest critical point", "Degree 15, mean absolute root normalized to one (p = 1)",
         _ROOT_CHECK + ", first absolute moment", _ROOT_WARN),
    23: ("Largest sampled minimum Smale ratio", "Degree 15, ten by ten grid on [-2,2]²",
         _ROOT_CHECK + ", nonzero denominators", "Use adaptive sampling and high precision near critical points."),
    24: ("Area excluded from the unit parameter square", "One centered degree-15 polynomial defining a single half-plane",
         _ROOT_CHECK + ", zero root sum and both intercepts in [0,1]", "Generalize to portfolios of half-planes. The notebook adds a size penalty."),
    25: ("Crouzeix norm ratio", "Positive 3x3 weighted shift with nonnegative quadratic coefficients",
         "Positive weights, coefficient signs and numerical radius via independent symmetric eigenvalue", "Numerical range is a disk here. Other matrices need certified range optimization."),
    26: ("Edge density to power 15 divided by H-density minus one", "H = K5,5 minus a 10-cycle, two equal blocks on 30 vertices",
         "Symmetry, valid weights, mean 0.5, SD 0.235 and positive homomorphism density", "Use more graphon blocks and an independent high-precision count."),
}


def run(i, seed):
    """Compare global redraws to local changes with coupled innovations."""
    if i not in _QUAL:
        raise ValueError(i)
    objective, instance, check, caveat = _QUAL[i]
    n = {14:4, 15:4, 16:4, 17:8, 18:15, 19:4, 25:5, 26:3}.get(i, 30)
    rng = np.random.default_rng(seed)
    current = rng.standard_normal(n)
    start = float(_metric(i, current))
    sign = -1 if i == 19 else 1
    a = b = start
    for noise in rng.standard_normal((24, n)):
        new = current + .23 * noise
        global_value = float(_metric(i, noise))
        local_value = float(_metric(i, new))
        assert np.isfinite([start, global_value, local_value]).all()
        if sign*global_value > sign*a:
            a = global_value
        if sign*local_value > sign*b:
            current, b = new, local_value
    return dict(scope='proxy' if i == 19 else 'direct', objective=objective,
                instance=instance, sense='min' if sign<0 else 'max', start=start,
                a=a, b=b, moves="A draws 24 fresh Gaussian parameter vectors. B adds the same draws scaled by 0.23 to its incumbent. Both keep strict improvements.",
                check=check, caveat=caveat)
