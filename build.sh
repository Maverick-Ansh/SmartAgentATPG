#!/usr/bin/env bash
# Rebuild both PDFs. Needs `tectonic` on PATH (or set TECTONIC=/path/to/tectonic).
set -e
TECTONIC="${TECTONIC:-tectonic}"
cd "$(dirname "$0")/paper"
for f in survey_short survey_full; do
  echo "=== building $f"
  "$TECTONIC" -X compile "$f.tex"
done
echo "done: paper/survey_short.pdf, paper/survey_full.pdf"
