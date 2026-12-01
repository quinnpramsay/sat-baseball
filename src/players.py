"""Player bios (height, handedness, position) from the MLB Stats API, one call per season."""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "players.parquet"


def height_in(h: str):
    # "6' 1\"" -> 73
    try:
        ft, inch = h.replace('"', "").split("'")
        return int(ft) * 12 + int(inch.strip() or 0)
    except Exception:
        return None


def main(y0: int, y1: int) -> None:
    rows = []
    for year in range(y0, y1 + 1):
        url = f"https://statsapi.mlb.com/api/v1/sports/1/players?season={year}"
        with urllib.request.urlopen(url, timeout=60) as r:
            people = json.load(r)["people"]
        for p in people:
            rows.append({
                "season": year,
                "player_id": p["id"],
                "name": p.get("fullName"),
                "height_in": height_in(p.get("height", "")),
                "weight": p.get("weight"),
                "bats": p.get("batSide", {}).get("code"),
                "throws": p.get("pitchHand", {}).get("code"),
                "position": p.get("primaryPosition", {}).get("abbreviation"),
                "birth_date": p.get("birthDate"),
            })
        print(year, len(people))
    pd.DataFrame(rows).to_parquet(OUT, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
