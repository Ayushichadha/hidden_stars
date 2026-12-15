# A Score Is Not a Policy · mathematical search experiments

Read [the four-page report](report.pdf), open [the offline explorer](explorer.html) in a browser or filter [the full table](catalogue.csv). The [external benchmark report](external/report.md) covers [145 optimization constants](external/tao.csv) and [27 Arena tasks](external/arena.csv). The studies here supplement the earlier manuscript. They have no record target.

## Verify and replay

Use Python 3.12 on Linux. In an extracted working copy, run

~~~sh
python3.12 -m venv /tmp/search-env
source /tmp/search-env/bin/activate
python -m pip install -r requirements.txt
bash check.sh
~~~

Once dependencies are installed, the 48 unit tests and protocol checks run offline. SHA-256 checks document file consistency. These studies were designed in stages and the protocols were kept locally. There was no external registration.

To regenerate the main summaries from stored trajectories and redraw the browser, use the commands below in a fresh copy. They overwrite the derived files. The HTML includes the data and requires no server. The optional test_browser.py uses Playwright and /usr/bin/chromium. The report is authored LaTeX with manually entered tables. Run pdflatex twice on report.tex with TeX Live, mathpazo and microtype to rebuild it.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python followup.py
python revisit.py
python diagnostic.py
python evaluate.py
python matched.py
python packing.py
python dashboard.py
bash check.sh
~~~

## Reading the data

- **Coverage.** inventory.json pins 67 unique statements and 53 distinct notebook digests. The additional HTML page numbered 68 repeats 67. screen.json includes five paired trials per ID and elapsed times in milliseconds. The labels direct, bound and proxy distinguish a restricted native objective, a sufficient construction for a bound and a surrogate. Bounds are IDs 27 and 44. Proxies are 19, 51, 53, 54 and 66. The controls in probes01.py through probes55.py differ between problems. Read the instance, moves, check and caveat columns before comparing results.
- **Source conflicts.** The probes document departures from notebook conventions. For example, the squarefree predicate in the page for ID 52 conflicts with the paper and the notebook uses an additional proxy. The page and notebook for 57 disagree about direction. The screen for 61 includes the endpoint while the controller experiment follows the interior-cut notebook scorer. local_examples.json and public_examples.json document independent checks of 63 public examples on 22 IDs. Replaying a construction is a narrower test than reproducing a published search.
- **Initial decisions.** routing.md and followup.md describe the two samples. In catalogue.csv the first scores, counts and tier refer to the five pilot starts. Fields beginning eval_ refer to the 80-start screen. selected is the development winner, gain uses that comparator and ci_low and ci_high are nominal. fresh_gain is the smaller signed gain over both constants on the 512 new starts, and fresh_lower uses the two corrected lower endpoints. Empty fields indicate no follow-up. The three columns in data/routing_*.npy and data/follow_*.npy contain the initial, A and B scores. Positive gain always favors the rule. Means are in native units.
- **Two observations.** revisit.md specifies the exact binary policies. In data/revisit_*.npz, u contains signed utility at the root, A and B midpoints, then AA, AB, BA and BB. diagnostic.csv compares the original threshold on pure plans, fixed AB, the binary live rule and a fitted continuous-score threshold choosing among four plans, on the same held-out rows. This last comparison is descriptive. All seven continuous-score rules chose AB for low initial utility and BB for high utility.
- **Automated search.** Read design.md and second_stage.md. Each of 11 policies has 256 test decisions per problem and starting regime in decisions.jsonl.gz, for 45,056 paths. Node 1 is the root. From node h, 2h means wide and 2h+1 means fine. Utility u and proposal scores raw in data/*_test.npz use the same indexing. Utility negates objectives to be minimized. policies.csv summarizes those paths. edits.jsonl contains all 2,560 training trials with parent rule, proposed instructions, change, duplicate flag and outcome. The archive remembers every attempted program. It does not deduplicate behaviorally equivalent instructions. The agent-authored codex_rule.py was fixed using development.json before testing. Automated rule edits use the stored training trees. No model API is required.
- **Verification and stage.** reference.py checks 65,536 held-out outcomes by running reviewed scoring cells with pinned hashes. It omits JIT compilation for ID 39 and the demo call for 61. matched.py checks another 65,536, as described in matched.md. The circle study in packing.md adds local geometric checks and 640 notebook comparisons per size. The circle worker uses conservative nearest-neighbor radii. Size transfer recalibrates the threshold at each size. The observed mixture of fresh and prepared starts is artificial.
- **External pilots.** See external/report.md for the finite problems, sources, verifier caveats and regeneration steps. Both pilot objectives have review warnings. No solution was uploaded.

## Regenerate from source

Use a new copy of the study. Check out the upstream repository and obtain the companion notebook below. If the remote notebook changes, inventory.py stops on a digest mismatch. The data shipped here support offline analysis without that download. The full commands recreate all problem runs and may take several minutes. Timing measurements and compressed file timestamps vary. Hashes of derived floating-point summaries can change on other numerical stacks.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/google-deepmind/alphaevolve_repository_of_problems.git /tmp/ae67
git -C /tmp/ae67 checkout --detach 8f447457957deac61e28bf1676746f0753b3b2f8
curl -fL https://raw.githubusercontent.com/google-deepmind/alphaevolve_results/master/mathematical_results.ipynb -o /tmp/ae_external.ipynb
mkdir -p data
python inventory.py /tmp/ae67 /tmp/ae_external.ipynb
python public_examples.py /tmp/ae_external.ipynb
python local_examples.py /tmp/ae67
python screen.py
python routing.py
python followup.py --regenerate
python revisit.py --regenerate
python diagnostic.py
python loop.py fit valid warm_fit warm_valid test warm_test
python controllers.py
python evaluate.py
python reference.py /tmp/ae67
python matched.py /tmp/ae67
python packing.py /tmp/ae67
python dashboard.py
~~~

## Credit

Problem titles, statements and metadata are from the [Mathematical Problem Repository for AlphaEvolve](https://github.com/google-deepmind/alphaevolve_repository_of_problems/tree/8f447457957deac61e28bf1676746f0753b3b2f8), copyright 2025 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted text, normalized whitespace and added our own experimental annotations and results. See Bogdan Georgiev, Javier Gómez-Serrano, Terence Tao and Adam Zsolt Wagner, [Mathematical exploration and discovery at scale](https://arxiv.org/abs/2511.02864), 2025. Problem 65 originates from the [IMO](https://www.imo-official.org/problems.aspx). The [companion notebook](https://github.com/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb) provides additional example data. Upstream notebook software is obtained separately under its own terms. Additional sources and links are in external/report.md.
