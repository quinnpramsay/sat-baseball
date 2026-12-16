#!/bin/zsh
# Full pipeline: data -> archetypes -> scoring -> validation.
# Assumes data/raw/statcast already downloaded (src/download.py 2021 2026).
set -e
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
KEY=${1:-graded}  # graded (official) | true | contact | expected | re24
$PY players.py 2021 2026
$PY umpires.py 2021 2026
$PY prepare.py
$PY archetypes.py
$PY batter_archetypes.py
$PY score.py --key $KEY --rebuild-pa
$PY validate.py --key $KEY
[ "$KEY" = graded ] && $PY section_weights.py   # optimal section weights for the total (v7)
[ "$KEY" = graded ] && $PY score.py --key xwoba  # official hitters' key: xwOBA outcome
[ "$KEY" = graded ] && $PY score.py --key xfip --side pitcher   # official pitchers' key: xFIP
[ "$KEY" = graded ] && $PY no_pull.py           # official v10: no pull at 100+ (v8/v9 outputs, if present, are compared)
$PY describe_archetypes.py > ../results/archetypes_readable.txt
$PY export_page.py
