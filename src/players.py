"""Player bios (height, handedness, position) from the MLB Stats API, one call per season.

Usage: python src/players.py 2021 2026            MLB -> data/raw/players.parquet
       python src/players.py 2021 2026 --minors   Triple-A, Double-A, Single-A -> data/raw/players_minors.parquet
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SPORTS = {"mlb": [1], "minors": [11, 12, 14]}  # 11 = Triple-A, 12 = Double-A, 14 = Single-A


def height_in(h: str):
    # "6' 1\"" -> 73
    try:
        ft, inch = h.replace('"', "").split("'")
        return int(ft) * 12 + int(inch.strip() or 0)
    except Exception:
        return None


def main(y0: int, y1: int, which: str = "mlb") -> None:
    rows = []
    for year, sport in ((y, s) for y in range(y0, y1 + 1) for s in SPORTS[which]):
        url = f"https://statsapi.mlb.com/api/v1/sports/{sport}/players?season={year}"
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
        print(year, sport, len(people))
    out = RAW / ("players.parquet" if which == "mlb" else "players_minors.parquet")
    pd.DataFrame(rows).drop_duplicates(["season", "player_id"]).to_parquet(out, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), "minors" if "--minors" in sys.argv else "mlb")
