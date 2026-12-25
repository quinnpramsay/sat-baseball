"""Home-plate umpire per game from the MLB Stats API schedule (one call per season).

Usage: python src/umpires.py 2021 2026            MLB -> data/raw/umpires.parquet
       python src/umpires.py 2021 2026 --minors   Triple-A, Double-A, Single-A -> data/raw/umpires_minors.parquet
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SPORTS = {"mlb": [1], "minors": [11, 12, 14]}


def main(y0: int, y1: int, which: str = "mlb") -> None:
    rows = []
    for year, sport in ((y, s) for y in range(y0, y1 + 1) for s in SPORTS[which]):
        url = (f"https://statsapi.mlb.com/api/v1/schedule?sportId={sport}&startDate={year}-03-01"
               f"&endDate={year}-11-30&gameType=R&hydrate=officials")
        with urllib.request.urlopen(url, timeout=120) as r:
            d = json.load(r)
        n = 0
        for day in d["dates"]:
            for g in day["games"]:
                hp = [o["official"]["id"] for o in g.get("officials", [])
                      if o["officialType"] == "Home Plate"]
                if hp:
                    rows.append({"game_pk": g["gamePk"], "hp_umpire": hp[0]})
                    n += 1
        print(year, sport, n)
    out = RAW / ("umpires.parquet" if which == "mlb" else "umpires_minors.parquet")
    pd.DataFrame(rows).drop_duplicates("game_pk").to_parquet(out, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), "minors" if "--minors" in sys.argv else "mlb")
