#!/bin/zsh
# Re-score and re-validate every answer key, then rebuild comparisons and pages.
# Two chains run in parallel (each fit is single-process; 2 BLAS threads each).
set -e
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p ../results/logs
run() { $PY -u score.py --key $1 > ../results/logs/score_$1.log 2>&1 && $PY -u validate.py --key $1 > ../results/logs/validate_$1.log 2>&1; }
( run graded && $PY section_weights.py > ../results/logs/weights.log 2>&1 && $PY -u score.py --key xwoba > ../results/logs/score_xwoba.log 2>&1 && $PY -u score.py --key xfip --side pitcher > ../results/logs/score_xfip.log 2>&1 && $PY -u no_pull.py > ../results/logs/no_pull.log 2>&1 && run re24 ) &
A=$!
( run contact && run expected && run true ) &
B=$!
wait $A; wait $B   # each fails the script if its chain failed
$PY make_ensemble.py
$PY compare.py > ../results/compare.log 2>&1
$PY make_report.py
$PY export_page.py
$PY poc_undervalued.py > ../results/logs/poc.log 2>&1
$PY make_poc_page.py
echo ALL DONE
