#!/usr/bin/env bash
# Short live demonstration (about 1.5 min): tests, the solver check, one Part A data set,
# the whole of Part B on the NIFTY 50 data, then the report rebuilt from saved results.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo "== unit tests";                        "$PY" -m pytest -q tests
echo; echo "== own ADMM against scikit-learn"; "$PY" check_sklearn.py
echo; echo "== one Part A data set";          "$PY" demo_one.py "$@"
echo; echo "== Part B on NIFTY 50";           "$PY" b_nifty.py --workers "${WORKERS:-6}"
echo; echo "== rebuild report from results";  "$PY" make_report_assets.py >/dev/null && ./build_pdf.sh
