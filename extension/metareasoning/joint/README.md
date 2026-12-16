# One policy against two controls at one price

[Manuscript](../../preprint/score-policy.pdf) · [Design](protocol.md) · [Results](data/results.json) · [Totals by initial size](data/strata.csv) · [Figure](joint.pdf)

We treated the earlier 32,768 starts as development evidence for this question. The unchanged policy fitted at 0.01 is evaluated at 0.025 on 65,536 additional starts. The experimental design was fixed locally at 5d94426. Internal hashes are consistency checks. There was no external registration.

| Decision | Gross total | Paid readings | Mean net vertices | Frozen minus alternative | Lower limit |
|---|---:|---:|---:|---:|---:|
| Frozen policy | 2,447,856 | 68,896 | 37.325037 | — | — |
| Best initial assignment by exact size | 2,444,994 | 0 | 37.307648 | +0.017389 | +0.007743 |
| Repeated threshold | 2,448,368 | 103,407 | 37.319684 | +0.005352 | +0.003465 |
| Best one-inspection rule given exact size | 2,447,508 | 55,017 | 37.325021 | +0.000016 | — |
| Best one-inspection rule given the initial bit | 2,447,507 | 55,035 | 37.324999 | +0.000038 | — |

The first two contrasts use approximate 95% simultaneous one-sided lower limits. The exact-size comparison maximizes the centered error over all clock assignments in every bootstrap draw. Training is fixed and the tail sizes are sparse. Both one-inspection controls use the evaluation outcomes for optimization. Their comparisons are descriptive. Gross outcomes favor repeated checking. The charge is in units of reward and does not estimate wall time or inference bills.

The frozen policy can be implemented by two predetermined inspection times while the set is below size 37. On this worker the threshold can only change once. The second reading adds 349 gross vertices and costs 346.525 against a single check after eight proposals. A post hoc paired normal interval per start spans zero. The separate exact eight-row example in test_calendar.py shows when choosing the next observation adaptively has value.

## Reproduce

Run these commands in this directory. The first requires only the Python standard library. The other checks use Python 3.12 with NumPy 2.3.5.

~~~sh
python check.py
sha256sum -c design.sha256 results.sha256
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v
python check.py --secondary
~~~

For a complete repeat use a new output directory. Each seed reconstructs all six terminal lists. Each list is checked against the integer definition of a cap set. The digest per seed covers the ordered lists serialized as compact JSON. The final command compares the array contents including all digests.

~~~sh
python collect.py reproduced
python -c "import numpy as np; a,b=map(np.load,['data/cohort.npz','reproduced/cohort.npz']); assert a.files == b.files and all(np.array_equal(a[k],b[k]) for k in a.files)"
~~~

The cohort arrays store consecutive seeds, initial sizes z, the five threshold indicators x, the six verified outcomes y and 32-byte digests. Convert byte arrays to signed integers before differencing. The full analysis on the archived cohort can be regenerated with `OPENBLAS_NUM_THREADS=1 python analyze.py summary`. Matplotlib 3.10.8 regenerates joint.pdf via figure.py. That plot shows descriptive repricing and the single inferential price.
