#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
unset BABYAI_DONE_ACTIONS
general=$(command -v "${1:-python}")
nav=$(command -v "${2:-$general}")
export MPLCONFIGDIR=$(mktemp -d)
export XDG_CACHE_HOME="$MPLCONFIGDIR"
(cd babyai && sha256sum -c design.sha256 && "$nav" analyze.py && "$nav" -m unittest test_study test_fresh)
"$nav" confirm.py
"$nav" bounds.py
(cd alf && sha256sum -c design.sha256 && "$general" -m unittest test_alf)
(cd geometry && sha256sum -c design.sha256 && sha256sum -c replication.sha256 && "$general" -m unittest test_geometry)
(cd math && "$general" -m unittest test_math test_replication)
(cd feedback_math && "$general" -m unittest test_feedback)
"$general" audit_search.py
"$general" timing.py
"$general" -m unittest test_prefix test_audits
"$general" figures.py
(cd ../queens && sha256sum -c replication.sha256 && "$general" -m unittest test_replication)
"$general" ../local.py
archive=../scout
if [ -d ../archive ]; then archive=../archive; fi
"$general" -m unittest discover -s "$archive"
