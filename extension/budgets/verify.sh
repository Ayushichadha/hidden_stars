#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for study in allocation transfer edit live reuse; do
    (cd "$study"
     for digest in *.sha256; do sha256sum --quiet -c "$digest"; done
     python -m unittest discover -v)
done
python paper/check.py
