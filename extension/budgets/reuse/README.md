# Can a race learn when to reuse cases?

[Protocol](protocol.md) · [Paper](../paper/budgets.pdf) · [All 5,632 decisions](outcomes.csv) · [Summary](summary.json) · [Covariance and planning analysis](diagnostics.json)

A controller compares eight candidate programs on 32 trials. It eliminates half after each round. P assigns the surviving programs shared cases, F uses independent cases. In the adaptive race, later rounds are paired if the average covariance of the surviving programs on shared starts is nonnegative. All policies use identical menus. Every race has the same elimination and replication schedule. The two uniform alternatives use four trials per program.

Across 512 new matched blocks on eight tasks, adaptive selection underperformed always sharing cases by 0.004281 normalized units (95% paired stratified percentile interval −0.007119 to −0.001843). It changed the recommendation 32 times, winning eight and losing 24. Mean performance of the exported program was highest for PPP. FFF saw the largest individual development gain. The primary comparison is adaptive against PPP.

In a subsequent diagnostic, all 90 decisions to switch to F based on negative covariance estimates had positive covariance on 16 unseen cases for the same survivors. Two decisions can come from the same campaign. This comparison is descriptive. No held-out outcomes informed the recommendations.

[Planning estimates](diagnostics.json) use previously recorded ASTRA trials. For illustration, an improvement of 0.002 in radius sum would require roughly 138 pairs of circle sessions. For a 0.02 sign-matrix difference the approximation gives 55 four-session blocks. These are separate two-sided 5%, 80%-power approximations. They are sensitive to the small pilot samples and should be checked by simulation before a new study. This follow-up generated no new live sessions.

## Verification

Run here with the shared research environment. The design was fixed at 4e06f01. Study data contain all requests and returned gains, an internal hash of the pre-evaluation recommendations and an outcome tensor for 16 fresh starts and all 16 programs per block. Hashes are local consistency checks.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c *.sha256
sha256sum -c data/sealed.sha256
python -m unittest discover -v
~~~

To repeat the collection with a new destination, run the following from this directory.

~~~sh
python study.py scratch collect
sha256sum scratch/runs.jsonl.gz > scratch/sealed.sha256
python study.py scratch holdout
~~~

In a separate checkout, place the new data under data/ and run report.py, diagnose.py and plot.py. Timing and compression headers vary. The 16 evaluation starts per block are matched across policies. Each requested trial consumes one full program execution under the accounting convention. Requests with identical program and start are cached across policies to save offline work. Preparation and physical CPU costs differ across arms.
