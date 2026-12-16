"""Download minor-league Statcast pitch data from Baseball Savant, one parquet per level-season-month.

Savant tracks (Hawk-Eye) only two minor-league levels (its search offers no others):
  AAA  Triple-A from 2022. Every game has pitch data, but in 2022 only the Pacific Coast
       League parks and Charlotte had batted-ball tracking (exit velocity, launch angle);
       minors.build_pa_minors drops the untracked games, which cannot be graded.
  A    Florida State League (Single-A) from 2021: NOT used. Double-A and High-A are not
       tracked (MLB's game feeds carry no pitch or batted-ball data for them either), so
       Single-A would be linked across a gap by very few bridge players. To download it
       anyway, add "A": 2021 to LEVELS.

Resumable: months already on disk are skipped. Regular season only.
Usage: python src/download_minors.py 2021 2026
"""
import calendar
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "statcast_minors"
RAW.mkdir(parents=True, exist_ok=True)
URL = ("https://baseballsavant.mlb.com/statcast-search-minors/csv?all=true&type=details&minors=true"
       "&player_type=pitcher&hfGT=R%7C&hfSea={y}%7C&hfLevel={lvl}%7C&game_date_gt={d}&game_date_lt={d}")
LEVELS = {"AAA": 2022}  # level -> first tracked season


def pull_day(level, day):
    url = URL.format(y=day[:4], lvl=level, d=day)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            if len(df) >= 24_900:
                raise RuntimeError(f"{level} {day}: {len(df)} rows, may be truncated")
            return df
        except RuntimeError:
            raise
        except Exception as e:
            if attempt == 5:
                raise RuntimeError(f"could not download {level} {day}: {e}")
            time.sleep(15 * (attempt + 1))


def pull_month(level, year, month):
    out = RAW / f"{level}_{year}_{month:02d}.parquet"
    if out.exists():
        return f"skip {out.name}"
    days = pd.date_range(f"{year}-{month:02d}-01", f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]}")
    parts = [pull_day(level, d.strftime("%Y-%m-%d")) for d in days]
    parts = [p for p in parts if p is not None and not p.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not df.empty:
        df = df[df["game_type"] == "R"].copy()
        df["level"] = level
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("string")
    df.to_parquet(out, index=False)
    return f"{out.name}: {len(df):,} pitches"


def main():
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(lvl, y, m) for lvl, first in LEVELS.items() for y in range(max(y0, first), y1 + 1)
            for m in range(3, 11)]
    with ThreadPoolExecutor(6) as ex:
        for msg in ex.map(lambda j: pull_month(*j), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
