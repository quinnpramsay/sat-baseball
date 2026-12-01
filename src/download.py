"""Download Statcast pitch-by-pitch data, one parquet file per season-month.

Resumable: months already on disk are skipped. Regular season only.
Usage: python src/download.py 2021 2026
"""
import sys
import calendar
import time
import socket

socket.setdefaulttimeout(120)  # a stalled Savant request should fail and retry, not hang
from pathlib import Path

import pandas as pd
from pybaseball import statcast, cache

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "statcast"
RAW.mkdir(parents=True, exist_ok=True)
cache.enable()


def pull_month(year: int, month: int) -> None:
    out = RAW / f"{year}_{month:02d}.parquet"
    if out.exists():
        print(f"skip {out.name}", flush=True)
        return
    start = f"{year}-{month:02d}-01"
    end = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]}"
    try:
        df = statcast(start, end, verbose=False, parallel=True)
    except Exception as e:  # Savant sometimes returns an error page; go day by day, slowly
        print(f"{year}-{month:02d}: bulk pull failed ({type(e).__name__}); retrying by day", flush=True)
        days = pd.date_range(start, end).strftime("%Y-%m-%d")
        parts = []
        for day in days:
            for attempt in range(5):
                try:
                    parts.append(statcast(day, day, verbose=False, parallel=False))
                    break
                except Exception:
                    time.sleep(20 * (attempt + 1))
            else:
                raise RuntimeError(f"could not download {day}")
        parts = [x for x in parts if x is not None and not x.empty]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if df is None or df.empty:
        print(f"{year}-{month:02d}: no games", flush=True)
        pd.DataFrame().to_parquet(out)
        return
    df = df[df["game_type"] == "R"]
    # pyarrow dislikes mixed object columns; coerce them to string
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    df.to_parquet(out, index=False)
    print(f"{year}-{month:02d}: {len(df):,} pitches", flush=True)


def main() -> None:
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    for year in range(y0, y1 + 1):
        for month in range(3, 11):  # March through October
            pull_month(year, month)


if __name__ == "__main__":
    main()
