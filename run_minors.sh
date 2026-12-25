#!/bin/zsh
# Triple-A and Double-A on the MLB scale (needs the MLB pipeline, ./run.sh, done first).
# Download (~1 hour) -> bios, umpires, affiliates -> archetypes -> bridge calibration and scores
# -> validation (~1.5 hours) -> site data and testing page.
set -e
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
$PY download_minors.py 2022 2026
$PY download_aa.py 2022 2026     # Double-A play-by-play (no tracking; graded by wOBA)
$PY players.py 2021 2026 --minors
$PY umpires.py 2021 2026 --minors
$PY affiliates.py 2021 2026
$PY prepare_minors.py
$PY archetypes_minors.py
$PY minors.py --rebuild-pa
rm -f ../data/processed/minors_holdout_*.pkl(N)   # held-out folds are cached; clear them after a recalibration
$PY -W ignore validate_minors.py
$PY export_page.py
$PY make_report.py
