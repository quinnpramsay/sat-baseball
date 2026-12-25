"""Park and weather: the parts of a question that are not the opponent.

On the SAT a question is the same question in any year. Here a question is the opponent's
archetype PLUS where and in what conditions it was asked:

  park   the ballpark in that season (MLB Stats API venue id + season; home team if unknown),
         because parks change (fences moved, new surfaces, humidors)
  temp   game-time temperature, in 10-degree bins
  wind   wind blowing out (+) or in (-), in mph, in bins
  humid  humidity bins, only if data/raw/weather.parquet has a `humidity` column

Each is an environment block in the model (score.env_cols): its effect is estimated, then set
to neutral, so every player is scored in the average park on an average day. Indoor games
(dome or roof closed) get their own "indoor" level for temperature and wind. A game with no
weather report gets "unknown" (estimated like any other level, then neutralised too).

Data: the MLB Stats API schedule, hydrated with weather and venue, one call per sport-season
(the same source as umpires.py). The API reports temperature (F), sky or roof ("Dome",
"Roof Closed", "Sunny", ...) and wind as text ("12 mph, Out To CF"). It has no humidity; to
use humidity, add a `humidity` column (percent) to data/raw/weather.parquet from any source,
keyed by game_pk, and rerun score.py --rebuild-pa.

Usage: python src/weather.py 2021 2026     MLB, Triple-A and Double-A -> data/raw/weather.parquet
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = RAW / "weather.parquet"
SPORTS = {1: "MLB", 11: "AAA", 12: "AA"}
INDOOR = {"dome", "roof closed"}
TEMP_EDGES = [50, 60, 70, 80, 90]
TEMP_LABELS = ["<50", "50s", "60s", "70s", "80s", "90+"]
WIND_EDGES = [-9.5, -4.5, 4.5, 9.5]            # out-component in mph (whole numbers in the feed)
WIND_LABELS = ["in 10+", "in 5-9", "calm", "out 5-9", "out 10+"]
HUMID_EDGES = [40, 60, 80]
HUMID_LABELS = ["<40", "40s-50s", "60s-70s", "80+"]
# how much of the wind blows straight out to center: toward a corner counts cos(45 deg)
DIRECTION = {"out to cf": 1.0, "out to lf": 0.7, "out to rf": 0.7,
             "in from cf": -1.0, "in from lf": -0.7, "in from rf": -0.7,
             "l to r": 0.0, "r to l": 0.0, "calm": 0.0, "varies": 0.0, "none": 0.0}


def parse_wind(text):
    """Wind as the feed writes it -> mph blowing out to center field (+ out, - in, 0 across
    or calm). '12 mph, Out To CF' -> 12.0, '10 mph, In From LF' -> -7.0. NaN if unreadable."""
    if not isinstance(text, str):
        return np.nan
    t = text.strip().lower()
    if t in ("calm", "none"):
        return 0.0
    m = re.match(r"(\d+(?:\.\d+)?)\s*mph\s*,?\s*(.*)$", t)
    if not m:
        return np.nan
    mph, direction = float(m.group(1)), m.group(2).strip()
    if mph == 0:
        return 0.0
    return mph * DIRECTION[direction] if direction in DIRECTION else np.nan


def _bin(x, edges, labels):
    out = pd.cut(pd.Series(x, dtype=float), [-np.inf] + edges + [np.inf], labels=labels, right=False)
    return out.astype(object).where(out.notna(), "unknown")


def features(w):
    """Weather table (game_pk, venue_id, condition, temp, wind[, humidity]) -> per game:
    venue, temp, wind[, humid] bins."""
    w = w.copy()
    indoor = w["condition"].fillna("").str.strip().str.lower().isin(INDOOR).to_numpy()
    out = pd.DataFrame({"game_pk": w["game_pk"].to_numpy()})
    out["venue"] = w["venue_id"].astype("Int64").astype(str).replace("<NA>", np.nan).to_numpy()
    temp = _bin(pd.to_numeric(w["temp"], errors="coerce"), TEMP_EDGES, TEMP_LABELS).to_numpy()
    wind = _bin(w["wind"].map(parse_wind), WIND_EDGES, WIND_LABELS).to_numpy()
    out["temp"] = np.where(indoor, "indoor", temp)
    out["wind"] = np.where(indoor, "indoor", wind)
    if "humidity" in w and w["humidity"].notna().any():
        humid = _bin(pd.to_numeric(w["humidity"], errors="coerce"), HUMID_EDGES, HUMID_LABELS).to_numpy()
        out["humid"] = np.where(indoor, "indoor", humid)
    return out.drop_duplicates("game_pk")


def add_question_features(pa, level_col=None, weather=None):
    """Adds park (venue and season), temp, wind (and humid, if available) to a PA table with
    game_pk, game_year and home_team. level_col: a column such as "level"; its value prefixes
    the park ("AAA:2532_2024") so parks at different levels stay apart. weather: the weather
    table (default: data/raw/weather.parquet)."""
    if weather is None and OUT.exists():
        weather = pd.read_parquet(OUT)
    if weather is not None:
        g = features(weather)
    else:
        print(f"no {OUT.name}: run src/weather.py; parks fall back to the home team, weather to 'unknown'")
        g = pd.DataFrame({"game_pk": pd.Series(dtype=pa["game_pk"].dtype), "venue": [], "temp": [], "wind": []})
    drop = [c for c in ("venue", "temp", "wind", "humid") if c in pa]
    pa = pa.drop(columns=drop).merge(g, on="game_pk", how="left")
    known = pa["temp"].notna().mean() if len(pa) else 0.0
    print(f"weather known for {known:.1%} of plate appearances")
    venue = pa["venue"].where(pa["venue"].notna(), "team:" + pa["home_team"].astype(str))
    prefix = pa[level_col].astype(str) + ":" if level_col else ""
    pa["park"] = prefix + venue.astype(str) + "_" + pa["game_year"].astype(str)
    for c in ("temp", "wind") + (("humid",) if "humid" in pa else ()):
        pa[c] = pa[c].fillna("unknown")
    return pa.drop(columns="venue")


def download(y0, y1, sports=SPORTS):
    rows = []
    for year in range(y0, y1 + 1):
        for sport in sports:
            url = (f"https://statsapi.mlb.com/api/v1/schedule?sportId={sport}&startDate={year}-03-01"
                   f"&endDate={year}-11-30&gameType=R&hydrate=weather,venue")
            with urllib.request.urlopen(url, timeout=120) as r:
                d = json.load(r)
            n = 0
            for day in d.get("dates", []):
                for g in day.get("games", []):
                    w = g.get("weather") or {}
                    rows.append({"game_pk": g["gamePk"], "level": SPORTS[sport], "season": year,
                                 "venue_id": (g.get("venue") or {}).get("id"),
                                 "venue_name": (g.get("venue") or {}).get("name"),
                                 "condition": w.get("condition"), "temp": w.get("temp"), "wind": w.get("wind")})
                    n += 1
            print(year, SPORTS[sport], n, "games")
    df = pd.DataFrame(rows).drop_duplicates("game_pk", keep="last")
    df["temp"] = pd.to_numeric(df["temp"], errors="coerce")
    if OUT.exists():  # keep a humidity column someone added
        old = pd.read_parquet(OUT)
        if "humidity" in old:
            df = df.merge(old[["game_pk", "humidity"]], on="game_pk", how="left")
    df.to_parquet(OUT, index=False)
    print(df.groupby(["season", "level"]).agg(games=("game_pk", "size"), with_temp=("temp", "count")))


if __name__ == "__main__":
    download(int(sys.argv[1]), int(sys.argv[2]))
