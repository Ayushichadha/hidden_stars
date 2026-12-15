"""Independent checks of eight public constructions linked from six pages.

USAGE   python public_examples.py /path/to/mathematical_results.ipynb
Source  https://github.com/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb
The notebook is data only. Never evaluate executable source from any cell.
"""
import ast
import hashlib
import json
import math
from itertools import combinations
from decimal import Decimal
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

SHA = '2cce2543e48c89aa3e91614272a698a0147dd2548ea11cf92f1292b7435d38ff'
SELECTION = {
    4: [(65, 'height_sequence_4', 1.4688)],
    5: [(78, 'best_sequence', .380924)],
    8: [(113, 'sphere_centers', 593)],
    48: [(100, 'found_points', .0365)],
    49: [(106, 'construction_1', .0309), (109, 'construction_2', .0278)],
    50: [(93, 'construction_1', 12.889266112), (96, 'construction_2', 4.165849767)],
}


def literal(source, name):
    """Extract the literal argument of one named np.array assignment."""
    for n in ast.parse(source).body:
        if not isinstance(n, ast.Assign) or not isinstance(n.targets[0], ast.Name):
            continue
        if n.targets[0].id != name:
            continue
        call = n.value
        if isinstance(call, ast.Call) and ast.unparse(call.func) == 'np.array':
            values = np.array(ast.literal_eval(call.args[0]))
            if values.dtype.kind not in "if" or not np.all(np.isfinite(values)):
                raise ValueError(name)
            return values
    raise KeyError(name)


def score(problem, x):
    if problem == 4:
        # The page asks for max(|f*f|), not |max(f*f)| in the sibling cell.
        assert x.ndim == 1 and np.min(x) < 0 and np.sum(x) != 0
        acc = [0.] * (2 * len(x) - 1)
        for i, a in enumerate(x):
            for j, b in enumerate(x):
                acc[i+j] += float(a*b)
        result = 2 * len(x) * max(map(abs, acc)) / math.fsum(x)**2
        other = 2 * len(x) * np.max(abs(np.convolve(x,x))) / np.sum(x)**2
        assert abs(other - result) < 1e-12
        return dict(value=result, metric="max absolute autoconvolution, normalized",
                    crosscheck_error=float(abs(result-other)), tolerance=1e-12,
                    caveat="The signed-function absolute peak is C3 prime, not the C3 example in cell 61.")
    if problem == 5:
        x = np.r_[x[:-1], x[::-1]]
        assert x.ndim == 1 and np.min(x) >= 0 and np.max(x) <= 1
        n = len(x)
        err = float(np.sum(x) - n/2)
        assert abs(err) <= 1e-12
        exact_err = sum(Decimal(str(v)) for v in x) - Decimal(n)/2
        result = 2 * max(math.fsum(x[i]*(1-x[i+j]) for i in range(n) if 0 <= i+j < n)
                         for j in range(1-n, n)) / n
        other = np.max(np.correlate(x, 1-x, mode='full')) * 2/n
        assert abs(other-result) <= 1e-12
        return dict(value=result, metric="peak overlap after mirroring", steps=n,
                    tolerance=1e-12, mass_sum_error=err, decimal_sum_error=str(exact_err),
                    crosscheck_error=float(abs(result-other)),
                    caveat="Floating point mass check on the mirrored sequence. Decimal rounding may affect exact feasibility.")
    if problem == 8:
        assert x.dtype.kind == 'i' and x.shape == (593, 11)
        points = x.tolist()  # Python integers avoid overflow on squaring.
        norms = [sum(v*v for v in p) for p in points]
        least = min(sum((a-b)**2 for a,b in zip(u,v)) for u,v in combinations(points, 2))
        assert min(norms) > 0 and least >= max(norms)
        return dict(value=len(points), metric="verified kissing configuration size in dimension 11",
                    pairs=math.comb(len(points),2), min_squared_distance=str(least),
                    max_squared_norm=str(max(norms)), squared_slack=str(least-max(norms)), tolerance=0,
                    caveat="Integer check of the sufficient separation lemma for this published example.")
    if problem in (48, 49):
        assert x.ndim == 2 and x.shape[1] == 2
        area = min(abs((a[0]-c[0])*(b[1]-c[1])-(a[1]-c[1])*(b[0]-c[0]))/2
                   for a,b,c in combinations(x.tolist(), 3))
        assert area > 0
        if problem == 48:
            assert x.shape == (11,2)
            a,b = x.T
            err = max(0., float(max(np.max(-b), np.max(b-math.sqrt(3)*a),
                                     np.max(b-math.sqrt(3)*(1-a)))))
            assert err <= 1e-12
            parent = math.sqrt(3)/4
        else:
            h = ConvexHull(x)
            a,b = x[h.vertices].T
            parent = abs(a @ np.roll(b,1)-b @ np.roll(a,1))/2
            err = float(abs(parent-h.volume))
            assert err <= 1e-12
        return dict(value=float(area/parent), metric="minimum normalized triangle area",
                    triples=math.comb(len(x),3), tolerance=1e-12, geometry_error=err,
                    caveat=("Equilateral reference. Error is maximum violated halfspace residual."
                            if problem == 48 else "Convex hull. Error compares shoelace and Qhull area."))
    if problem == 50:
        assert x.shape in [(16, 2), (14, 3)]
        sq = [sum((a-b)**2 for a,b in zip(u,v)) for u,v in combinations(x.tolist(), 2)]
        assert min(sq) > 0
        return dict(value=max(sq)/min(sq), metric="squared max/min distance ratio",
                    pairs=len(sq), tolerance=1e-8, raw_ratio=math.sqrt(max(sq)/min(sq)),
                    caveat="Compare the squared ratio with approximate notebook captions. Floating point coordinates.")
    raise KeyError(problem)


def run(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Notebook digest differs. Inspect and re-pin before use.")
    cells = json.loads(data)['cells']
    out = {}
    for p, blocks in SELECTION.items():
        rows = []
        for idx, name, ref in blocks:
            cell = cells[idx]
            x = literal(''.join(cell['source']), name)
            result = score(p,x)
            error = result['value']-ref
            result.update(data_cell_zero_based=idx, data_cell_colab_id=cell['metadata']['id'],
                          literal=name, literal_shape=list(x.shape), caption=ref,
                          minus_caption=error, notebook_sha256=SHA)
            if p in (4,5):
                meets = error <= 0
            elif p == 8:
                meets = error == 0
            elif p == 48:
                meets = error > 0
            elif p == 49:
                meets = abs(error) < 1e-4  # captions report only four decimal places
            else:
                meets = abs(error) < result['tolerance']
            result['caption_check'] = meets
            rows.append(result)
        out[str(p)] = rows
    return out


if __name__ == '__main__':
    results = run(sys.argv[1])
    print(json.dumps(results, indent=2))
    Path('public_examples.json').write_text(json.dumps(results, indent=2)+'\n')
