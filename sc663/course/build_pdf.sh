#!/usr/bin/env bash
# Compile the report (about 10 s) and save it under the submission name.
set -euo pipefail
cd "$(dirname "$0")/report"
tectonic -X compile report.tex
cp report.pdf SC663_23B1522_Jash_Dalal.pdf
echo "built report/SC663_23B1522_Jash_Dalal.pdf"
