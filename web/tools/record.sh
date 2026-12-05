#!/usr/bin/env bash
# Records SciPy's answers for the site's figures with the SciPy the conformance suite pins
# (fsci_runtime::scipy_incumbent: SciPy 1.17.1, NumPy 2.4.3), in a virtual environment of its own
# at web/.oracle. The figures compare FrankenSciPy, running live in the page, against these.
#
#   bash tools/record.sh              every chapter
#   bash tools/record.sh hero casp    some of them
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
venv="$here/.oracle"
if [ ! -x "$venv/bin/python" ]; then
  uv venv -q --python 3.13 "$venv"
  uv pip install -q --python "$venv/bin/python" "scipy==1.17.1" "numpy==2.4.3"
fi
exec "$venv/bin/python" -I "$here/tools/record.py" "$@"
