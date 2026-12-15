#!/usr/bin/env bash
# Read-only checks of the new evidence. No API calls or simulator required.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python check_result.py
bash metareasoning/verify.sh
(cd autoresearch && bash check.sh)
