# Earlier experiments and preprint

[Current study](README.md)

Read [the earlier draft](paper/score.pdf), [primary-source notes](literature.md), [Scout analysis](scout/report.md) and [Astrax analysis](astra/report.md). This earlier version preserves the longer account of the original model and search archives. The original repositories and arXiv record are unchanged.

The original Scout input CSVs come from hidden_stars commit 72c6354408857fd0fe1f098b1d483774c0db9344. Only the earlier Astrax analysis requires an additional archive. For a full run, obtain the pinned Astrax revision in a sibling directory. From the root of a fresh hidden_stars checkout run

~~~sh
git clone https://github.com/Ayushichadha/astrax.git ../astrax
git -C ../astrax checkout --detach 195cfee23d1be08528c7f07c66c06c72324a1d95
cd extension
~~~

## Reproduce the extension

Use Python 3.12, Linux with GNU coreutils, g++ (tested with GCC 14.2.0 on Debian), and TeX Live with latexmk, Palatino and the packages listed in paper/score.tex. From this directory in a fresh virtual environment run

```sh
python -m pip install -r requirements.txt
bash reproduce.sh
```

This regenerates the tables of results in JSON and CSV, reruns 22 unit checks, redraws the figures and compiles the paper. It overwrites generated outputs locally. The LaTeX prose and tables are authored text, not dynamically replaced. The tested C++ standard library matters for reproducing uniform integer draws. No API calls, credentials, checkpoint access or network services are used by the reproduction script. The archived agent choices are replayed. A new model response is not required.

The original paper's independent bootstrap script is in the full Scout repository. Running it separately verified the reported 0.001350815 oracle gap. The original CPU suite passed 91 tests and skipped 3 archive-dependent checks. The extension package includes only the public inputs needed for the new analyses, not the original training environment.

## How to read the outputs

- scout/summary.json and choices.csv give the cross-fitted endpoint policies. feedback.json and feedback.csv compare them with re-fits using only the earliest features. robustness.json gives the sensitivity refits and clock selection across seeds. local.py prints the local-to-terminal join.
- astra/results.json, decisions.csv and sensitivity.json cover nine task/window cells, construction checks, policy selection and 500 training perturbations.
- queens/protocol.md and followup.md cover stages one and two. study.py compiles worker.cpp and writes results.json, heldout.csv and pilot.csv. followup.py appends a block to the first search path for the optional case and writes followup.json. The full random streams regenerate from the recorded IDs. Stage 3 is a separate implementation in replicate.cpp. Run replicate.py to regenerate replication.json. Its 16 counts per size encode all combinations of trigger, early success, late success and no-restart success in that order, with the trigger as most significant bit. See replication.md for the frozen comparisons.
- queens/prompt.txt, cards.txt and restart.txt preserve the experimental instruction, observations and selected card IDs. The prompt retains its original workspace path. The scoring program uses local relative paths. Hashes are consistency checks, not proof of public registration.
