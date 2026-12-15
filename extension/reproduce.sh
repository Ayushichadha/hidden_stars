#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/score-mpl}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/score-cache}"
archive=../../astrax/papers/metacontrol/artifacts/fresh-action-evidence.tar.gz
python scout/replay.py
python scout/feedback.py
python scout/robustness.py
python local.py
(cd astra && python experiment.py "../$archive" && python sensitivity.py "../$archive")
(cd queens && sha256sum -c followup.sha256 && python study.py && python followup.py && python replicate.py)
for suite in scout astra queens; do
    python -m unittest discover -s "$suite" -v
done
python figures.py
(cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode score.tex)
