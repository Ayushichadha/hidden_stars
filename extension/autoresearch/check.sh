#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in *.sha256; do sha256sum -c "$f"; done
python -m unittest discover -v
(
  cd external
  sha256sum -c plan.sha256
  python -m unittest -v test_external
)
