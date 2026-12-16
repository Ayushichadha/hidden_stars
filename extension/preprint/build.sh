#!/usr/bin/env bash
# Compile in an isolated scratch directory, then publish only the PDF and source.
set -euo pipefail
cd "$(dirname "$0")"
destination=${1:-"$PWD/build"}
mkdir -p "$destination"
destination=$(realpath "$destination")
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT
export PYTHONDONTWRITEBYTECODE=1
python assemble.py "$source_dir"
(
    cd "$source_dir"
    latexmk -pdf -interaction=nonstopmode -halt-on-error policy.tex
    if grep -E 'Overfull|undefined references|multiply defined|undefined citations|Citation .* undefined|Reference .* undefined' policy.log; then
        exit 1
    fi
    if grep -E '^Warning--' policy.blg; then exit 1; fi
    python - "$destination" <<'PY'
from pathlib import Path
import zipfile, sys
out = Path(sys.argv[1])
with zipfile.ZipFile(out/'Score-Policy-LaTeX.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path('.').iterdir()):
        if p.suffix in ('.bib','.bbl','.tex','.png','.pdf') and p.name != 'policy.pdf':
            z.write(p)
PY
    cp policy.pdf "$destination/A-Score-Is-Not-a-Policy.pdf"
)
