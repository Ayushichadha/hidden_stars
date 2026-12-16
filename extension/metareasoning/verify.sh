#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for name in agents cap baby theory household spencer confirmation control transfer joint inspection; do
  (
    cd "$name"
    for file in *.sha256; do if [ -f "$file" ]; then sha256sum -c "$file"; fi; done
    if compgen -G 'test*.py' > /dev/null; then python -m unittest discover -v; fi
  )
done
python -m unittest -v test_integrated
