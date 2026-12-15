# Benchmark replications

These experiments supply the earlier comparisons in [A Score Is Not a Policy](../metareasoning/paper/preprint.pdf). The [selective observation experiments](../metareasoning/) use new evaluation samples and reuse some of the data here for fitting.

Use Python 3.12 on Linux. Start from this directory in a working copy.

## Verify the evidence

Install the requirements in a virtual environment and use a single BLAS thread. The verification script takes two optional Python executable paths, one for general analysis and one for the BabyAI environment. Both default to python on PATH. No network connection, paid service, model checkpoint or GPU is needed after installation.

~~~sh
python3.12 -m venv /tmp/revision
source /tmp/revision/bin/activate
python -m pip install -r requirements.txt
bash check.sh
~~~

This recomputes learned choices, paired estimates, empirical optima and the one-sided bound on the supplied navigation records. It checks the mathematical constructions, paired inference and action hashes. It also checks the household study, archived recurrent worker and queens replication, and regenerates the first two manuscript figures under paper/. Re-running regenerates derived summaries in place. Use a separate checkout to compare regenerated outputs with the archived files. Scripts for the full construction runs use exclusive creation to protect the initial evidence.

## Evidence by section

| Evidence | What to inspect |
|---|---|
| Observation histories and upper bound | prefix.py, bounds.py, test_prefix.py and test_audits.py |
| Navigation | babyai/report.md, confirmation.md, confirm.py, confirmation.csv, confirmation.json, bounds.json |
| First two discrete construction studies | math/report.md, math/replication.md, math/*_new.json |
| All 36 initial rules per task | feedback_math/protocol.md, feedback_math/report.md and feedback_math/summary.json |
| Geometry | geometry/report.md, geometry/replication.md and geometry/fresh_results.json |
| Descriptive one-bit audits | audit_search.py, search_bounds.json, timing.py and timing.json |
| Household games and recorded decisions | alf/README.md, alf/agent_protocol.md, alf/prompt.txt, alf/batch*.txt and alf/choices.csv |
| Original recurrent reasoner | Adjacent scout/ replay directory, local.py and original CSV inputs in the repository |
| Changing the legal default | Adjacent queens/replication.md, replicate.cpp, replicate.py and replication.json |

The four task directories and feedback_math include separate instructions for full generation and seed ranges. All clocks with a common seed share randomness up to the intervention. Treat the second and third cohorts as new random starts on the same workers. Design notes and digests document internal sequencing. They have no externally certified timestamp. Supplied choices support rescoring the language-agent pilot, whose exact generation settings are unavailable. The original recurrent weights and source-family identifiers are unavailable. Treat this part as a replay of an existing experiment.

For the archived worker, the Python scripts replay.py, feedback.py and robustness.py in the adjacent replay directory can be run in that order to refit from the supplied CSVs. The queens directory also contains the independent follow-up implementation. Run python replicate.py there with g++ supporting C++17 to regenerate the full joint counts.

Tested versions include NumPy 2.3.5 and scikit-learn 1.8.0. The BabyAI environment used SciPy 1.18.1, other analyses used SciPy 1.17.0. To reconstruct separate environments exactly, use babyai/requirements.txt for the second interpreter. The main requirements file pins common direct dependencies. C++ generation used g++ 14.2 with libstdc++. Standard-library random number mappings can vary by platform.
