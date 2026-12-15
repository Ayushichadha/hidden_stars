# Independent checks on two public problem collections

On 15 December 2026 we screened the optimization constants table and tested the Python evaluators for every task listed by the EinsteinArena public API snapshot. Two of those tasks support simple exact integer checks. They let us compare changing strategy during a search with deciding at the start. Both pilots illustrate a failure mode. Neither establishes that repeated feedback improves the measured objective.

## What was covered

| Collection | Scope | Evidence |
|---|---|---|
| [Optimization Constants in Mathematics](https://teorth.github.io/optimizationproblems/) by Damek Davis, Paata Ivanisvili, Terence Tao and contributors | 145 table rows screened | [tao.csv](tao.csv) includes URLs, display labels, snapshot bounds and triage |
| [EinsteinArena API](https://einsteinarena.com/api/problems) | 27 listed tasks and 35 evaluator checks | [arena.csv](arena.csv) gives source links, test inputs by name, flags and scores |
| Two overlapping tasks | 96 tuning and 256 test starts per task, five fixed switch times | [summary.json](summary.json) and compressed construction records |

### Table screening

The triage uses the index and proposed finite test methods. It is a research shortlist. It does not establish a finite reduction for every constant. We classified 28 additional entries as plausible finite tests with checkable candidate scores, 74 as requiring work on discretization, sampling or normalization, and 39 as deferred because we had no inexpensive objective to recommend. The remaining four entries identify the two pilots here and two earlier finite workers on cap sets and independent sets in a power of a 7-cycle. The latter two are tracked separately in the ICML draft.

The index snapshot preserves asterisks indicating minimal verification and can contain unreviewed or superseded claims. Its lower and upper bounds serve as metadata only. A finite experiment rarely determines a limiting constant. For identifiers we use the final path component of each link, e.g. 98a corresponds to the site's display number 98. The HTML snapshot has SHA-256 c0f3b4353f866caa8751aa155d623f22b013e8481274dffd9ce02a5d6522a02b. The source is subject to change.

### Arena evaluator checks

The [public source snapshot](https://github.com/vinid/einstein-arena/tree/5baf6361a3e0e2123edb98f676ef44f7ab081ad6) defines a Python function for each of the 27 listed tasks. We ran all 31 matching solutions shipped in the repository's baseline JSON files across 23 tasks. For three additional kissing-number sizes we evaluated simple random integer vectors to exercise overlap loss. The last task used [Dobbelaere's 16-wire, 60-comparator sorting network](https://bertdobbelaere.github.io/sorting_networks.html#N16L60D10). All 35 evaluations returned finite scores. Nonzero overlap in kissing problems indicates a failed packing. A finite score demonstrates a working evaluation path only. These checks exclude the website's input middleware and remote scoring service. No external submissions were made.

Ten task files carry an active-review warning, including both pilots. Seven contain a hidden flag despite API listing. The inventory retains both flags. The AE reference column records explicit section references in the source and the Tao column marks related problems. These references do not imply identical metrics. For example, the flat polynomial verifier uses a sampled maximum and divides by the square root of 71 for 70 coefficients. The expression in AlphaEvolve problem 28 would divide by the square root of 70 for degree 69. Directly pooling those scores would be inappropriate.

## Two switching experiments

The [internal protocol](protocol.md) fixes candidate generators, thresholds, samples and summary metrics. We used the same initial construction and exogenous random tape across all five switch schedules per start. Each schedule consumes eight candidate proposals. A broad proposal starts over. A local proposal repairs the best construction so far. A clock k specifies k broad windows of two proposals each before switching permanently. Clock four stays broad. We selected the best clock, an initial signal threshold assigning one of two arbitrary clocks and a repeatedly checked threshold on the tuning starts. Each test decision consulted only the pre-switch prefix. The tests verify this property by replacing later observations and checking earlier decisions.

The official repository verifiers scored all 3,520 terminal constructions locally, including tuning data. Independent checks use determinants for the grid and all 1,024 sign vectors for the sign matrices. The supplied evidence includes every construction, its seed and score, pre-action observations, selected timings and plans. All intervals below are paired 95% percentile bootstrap ranges over 256 held-out starts from 10,000 draws conditional on tuning. They are exploratory. The mean hindsight outcome uses the best realized time on each start. The native units differ across tasks.

| Task | Tuned clock | Initial signal | Repeated signal | Hindsight | Repeated minus clock [95%] |
|---|---:|---:|---:|---:|---:|
| Grid cardinality | 68.9102 | 68.9102 | 68.9219 | 70.1484 | +0.0117 [0, 0.0313] |
| Discrepancy divided by √10 | 0.71645 | 0.72139 | 0.71151 | 0.78316 | −0.00494 [−0.02718, 0.01729] |

**No three in line.** The [Arena task](https://einsteinarena.com/problems/no-three-in-line-75) maximizes a subset of the 75 by 75 lattice with no three collinear points. [Entry 98](https://teorth.github.io/optimizationproblems/constants/98a.html) concerns asymptotic density. Each restart attempts 120 randomly ordered grid points. Repair keeps a random half of the incumbent rounded down and attempts the same 120 points. The initial assignment chose immediate repair on either side of the threshold. The repeated rule switched at 53 points, the smallest observed tuning signal. It switched immediately on all 96 tuning starts and on 254 of 256 new starts. The two remaining starts improved by one and two points. This is weak evidence for feedback because the policy almost always implements a clock. The 148-point construction supplied with the verifier is a much stronger starting point than our exploratory worker. Future tests should make broad search competitive before learning a switch rule.

**Spencer discrepancy.** The [Arena task](https://einsteinarena.com/problems/spencer-discrepancy) permits sign matrices up to order 20. [Entry 10c](https://teorth.github.io/optimizationproblems/constants/10c.html) concerns bounded real matrices of arbitrary order. We restricted the experiment to order ten. A broad proposal draws fresh independent signs and a local proposal flips a random entry. We maximize the minimum over sign vectors x of the maximum absolute coordinate of Ax, divided by √10. Ties favor fewer minimizers up to overall sign. The repeated rule switches when there are at most seven such minimizers. It chose clocks 0 to 4 respectively on 143, 90, 18, 2 and 3 starts. It changed 166 decisions relative to clock one, winning 10 and losing 12. The other 144 changes left the terminal discrepancy unchanged. Its gain versus initial assignment was −0.00988 [−0.02965, 0.00988]. This task offers a useful diagnostic for changes in action with little terminal value. The available outcome range is very coarse at this size. Only 60 starts yielded different measured scores across schedules.

## Reproduction

Use Python 3.12 and NumPy 2.3.5 for the supplied evidence. From this directory, run the offline tests with the following commands.

~~~sh
sha256sum -c plan.sha256
python -m unittest -v test_external
~~~

Full regeneration uses the public Arena source, SciPy, SymPy and the following commands in a fresh copy. The scripts check the recorded Python verifier hashes before running any evaluator. The two scripts overwrite their own derived results. The API snapshot is provided in arena-api.json. No remote evaluation, account or access token is needed.

~~~sh
git clone https://github.com/vinid/einstein-arena.git /tmp/arena-replay
git -C /tmp/arena-replay checkout --detach 5baf6361a3e0e2123edb98f676ef44f7ab081ad6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python arena.py /tmp/arena-replay
python pilot.py /tmp/arena-replay
python -m unittest -v test_external
~~~

The table extraction script catalogue.py requires lxml, tested with version 6.1.1. Run python catalogue.py followed by the original HTML path. A SHA-256 check detects if the source page has changed. The frozen CSV is supplied for offline analysis. Labels are manually assigned to stable URL slugs in the script. The transparent fallback for unclassified entries is defer.
