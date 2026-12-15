#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python proof/check.py
for name in worker matrix live; do
    (cd "$name" && python -m unittest discover -v)
done
(cd live && sha256sum -c results.sha256 && python analysis.py --replay && python replay_cpu.py && sha256sum -c results.sha256)
