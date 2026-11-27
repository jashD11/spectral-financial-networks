#!/usr/bin/env bash
# Reproduce every figure, table and number in the report from scratch (about 70 min on
# 6 workers). Results go to results/, report assets to report/, then the PDF is built.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
W="${WORKERS:-6}"
step() { echo; echo "== $1 (expected: $2)"; }
step "unit tests" "5 s";                           "$PY" -m pytest -q tests
step "own ADMM against scikit-learn" "5 s";        "$PY" check_sklearn.py
step "Part A and C2 simulation, 240 data sets" "55 min"; "$PY" a_simulation.py --workers "$W"
step "Part A summaries" "5 s";                     "$PY" a_summary.py
step "Part A: why, and edge strength" "1 min";      "$PY" a_why.py --workers "$W"
step "Part B: choose lambda by simulation" "1 min"; "$PY" b_lambda.py --workers "$W"
step "Part B: NIFTY 50 stability and matched simulation" "1 min"; "$PY" b_nifty.py --workers "$W"
step "Part C2: matched edge counts" "1 min";        "$PY" c2_matched.py --workers "$W"
step "Laplacian aside (appendix)" "5 min";          "$PY" laplacian_aside.py --workers "$W"
step "report figures, tables and numbers.tex" "10 s"; "$PY" make_report_assets.py
step "PDF" "10 s";                                  ./build_pdf.sh
