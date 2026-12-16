# When is the next confidence reading worth scheduling?

[Paper, Section 15](../../preprint/score-policy.pdf) · [Primary design](protocol.md) · [Plans](data/plans.json) · [Results](results.json) · [Online times](timing.csv) · [Figure](inspection.pdf)

The experiment isolates whether the timing of future inspections should depend on what earlier inspections revealed. Both policies can commit to any remaining prediction time and stop buying readings. A calendar can even depend on the initial confidence bin. The adaptive policy can change the timing of a future reading without committing. Both classes are optimized by exact dynamic programming. We compare the learned adaptive policy to the calendar learned on the same training data and the best calendar attainable on all evaluation outcomes.

| Setting | Test units | Adaptive | Fitted calendar | Best calendar on test | Gap to best on test |
|---|---:|---:|---:|---:|---:|
| Neural codeword, noise 1.9 | 3,145,728 messages | 0.622523 | 0.620923 | 0.620981 | +0.001541 |
| Same policies, noise 2.2 | 786,432 messages | 0.525847 | 0.523864 | 0.527511 | −0.001664 |
| Refit policies, noise 2.2 | 3,145,728 fresh messages | 0.528325 | 0.528246 | 0.528246 | +0.000079 |
| Optical digits, price 0.025 | 597 images | 0.417938 | 0.417938 | 0.418048 | −0.000109 |
| Optical digits, price 0.005 | Same 597 images | 0.445429 | 0.445429 | 0.445429 | −0.00000034 |

Entries are means of exact classification minus 0.07 per extra round and the reading price per paid inspection. The transmission price is 0.025. Deltas use unrounded quantities. Confidence is quantized to four bins, with up to six rounds. The message experiment deliberately uses a setting chosen on development data. The one-sided 95% lower bound against the best population calendar is 0.001459 for these three workers in the original channel. See [the follow-up](followup.md) and [digit design](digits.md) for what changed between cohorts. The digit worker hit its preset training cap before convergence. Writer independence cannot be assumed.

## What the test proves

For a fixed comparator, multiply the positive factors 1 + 0.018 × (paired gain − proposed margin) across independent messages. Under the null, one population-optimal comparator has an expected product at most one. To reject at 5%, the minimum product over all comparators must be at least 20. The analysis solves for that minimum by backward induction on negative log factors. A second implementation checks every calendar using prefix sums. This test conditions on the three workers and the frozen learned policies. It does not cover additional tasks, worker training randomness, or arbitrary confidence features.

The [known-channel control](posterior.json) substitutes exact class posteriors on the same streams and uses the same bins. Recalibrated posterior policies tie at higher noise. [Online dispatch](online.cpp) is an independent C++ implementation. It times actual confidence and prediction calls with the measurement stream in memory. Batch CPU differences against a fitted calendar were inconclusive by the paired median bootstrap. CPU excludes signal generation and model training. The logs contain no language model calls or provider-side costs.

## Replay and regenerate

With the study dependencies in ../../requirements.txt installed, run these here.

~~~sh
sha256sum -c *.sha256
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v
~~~

Each codeword histogram has 1,024 rows for five base-four confidence symbols, earliest most significant, and 64 columns for six correctness bits, earliest least significant. Each cell counts complete paths. All decisions and both versions of the test statistic are recoverable from these sufficient statistics. Compressed training files also contain network weights. The digit arrays retain per-path observations in image order, with 512 rows per image.

To regenerate everything, work in a fresh scratch directory. The analysis scripts use paths relative to their own location. The same NumPy and scikit-learn versions and numerical backend matter. Process times will differ. C++ compilation uses g++ and the recorded runs used a single BLAS thread.

~~~sh
scratch=$(mktemp -d)
cp *.py online.cpp "$scratch/"
cd "$scratch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python design.py fit data
python design.py evaluate data
python analyze.py
python recalibrate.py fit
python recalibrate.py collect
python recalibrate.py analyze
python bayes.py
python digits.py fit
python digits.py test
python timing.py timing.csv
python figure.py
python -m unittest discover -v
~~~

The primary freeze is bb4d184, recalibration is 82b6a97 and optical digit policy fitting is 14b9906. These local commits document the sequence and do not constitute external registration.
