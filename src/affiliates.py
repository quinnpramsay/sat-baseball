"""Minor-league teams -> MLB parent organization, from the MLB Stats API (one call per level-season)."""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "affiliates.parquet"
SPORTS = {11: "AAA", 12: "AA", 14: "A"}


def main(y0, y1):
    mlb = {}
    rows = []
    for year in range(y0, y1 + 1):
        with urllib.request.urlopen(f"https://statsapi.mlb.com/api/v1/teams?sportId=1&season={year}", timeout=60) as r:
            for t in json.load(r)["teams"]:
                mlb[t["id"]] = t["abbreviation"]
        for sport, level in SPORTS.items():
            with urllib.request.urlopen(f"https://statsapi.mlb.com/api/v1/teams?sportId={sport}&season={year}", timeout=60) as r:
                for t in json.load(r)["teams"]:
                    rows.append(dict(season=year, level=level, abbrev=t["abbreviation"], name=t["name"],
                                     league=t.get("league", {}).get("name"), parent=mlb.get(t.get("parentOrgId"))))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(df.groupby(["season", "level"]).size(), df.head())


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
