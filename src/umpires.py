"""Home-plate umpire per game from the MLB Stats API schedule (one call per season)."""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "umpires.parquet"


def main(y0: int, y1: int) -> None:
    rows = []
    for year in range(y0, y1 + 1):
        url = (f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&startDate={year}-03-01"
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
        print(year, n)
    pd.DataFrame(rows).drop_duplicates("game_pk").to_parquet(OUT, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
