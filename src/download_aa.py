"""Double-A plate appearances from the MLB Stats API game feeds.

Double-A has no public pitch or batted-ball tracking, so it has no exit velocity, launch angle
or xwOBA, and its pitchers and hitters cannot be put in archetypes from their own data. It
does have play-by-play: who batted, who pitched, and how each plate appearance ended. That is
all the wOBA answer key needs (answer_keys "woba"), so Double-A can take the test.

Each plate appearance is written with the same column names as the Statcast tables, so
minors.build_pa_minors treats it like a Triple-A one. Tracking columns are left empty.
Approximations, because the feed gives the state after each play, not before it:
  * runners and outs before a PA = the state after the previous PA in the half-inning (a
    stolen base or pickoff during the PA is counted as if it happened before it);
  * catcher = the fielding team's starting catcher;
  * times through the order = batters this pitcher has faced in the game // 9 + 1.

One parquet per season-month in data/raw/aa_pa/, resumable (months on disk are skipped).
Usage: python src/download_aa.py 2022 2026
"""
import calendar
import json
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "aa_pa"
SPORT = 12  # Double-A
SCHEDULE = ("https://statsapi.mlb.com/api/v1/schedule?sportId={sport}&startDate={a}&endDate={b}"
            "&gameType=R")
FEED = "https://statsapi.mlb.com/api/v1.1/game/{pk}/feed/live"
EMPTY = ["woba_value", "launch_speed_angle", "estimated_woba_using_speedangle", "bb_type"]


def get_json(url, tries=6):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if attempt == tries - 1:
                raise RuntimeError(f"could not download {url}: {e}")
            time.sleep(10 * (attempt + 1))


def starting_catchers(box):
    """{"home": id, "away": id}: the first catcher in each batting order."""
    out = {}
    for side in ("home", "away"):
        t = box["teams"][side]
        for pid in t.get("battingOrder", []):
            pos = t["players"].get(f"ID{pid}", {}).get("position", {}).get("abbreviation")
            if pos == "C":
                out[side] = pid
                break
    return out


def parse_feed(feed):
    """One game's feed -> one row per plate appearance, Statcast column names."""
    gd, ld = feed["gameData"], feed["liveData"]
    pk = gd["game"]["pk"]
    date = gd["datetime"]["officialDate"]
    home, away = gd["teams"]["home"]["abbreviation"], gd["teams"]["away"]["abbreviation"]
    catcher = starting_catchers(ld["boxscore"])
    rows, faced = [], Counter()
    half, bases, outs = None, (None, None, None), 0
    for play in ld["plays"]["allPlays"]:
        ab, m = play["about"], play["matchup"]
        if (ab["inning"], ab["halfInning"]) != half:
            half, bases, outs = (ab["inning"], ab["halfInning"]), (None, None, None), 0
        if not ab.get("isComplete", True):
            continue
        top = ab["halfInning"] == "top"
        pitcher = m["pitcher"]["id"]
        rows.append({
            "game_pk": pk, "game_date": date, "game_year": int(date[:4]), "level": "AA",
            "batter": m["batter"]["id"], "pitcher": pitcher,
            "stand": m.get("batSide", {}).get("code"), "p_throws": m.get("pitchHand", {}).get("code"),
            "home_team": home, "away_team": away, "inning_topbot": "Top" if top else "Bot",
            "events": play["result"].get("eventType"),
            "on_1b": bases[0], "on_2b": bases[1], "on_3b": bases[2], "outs_when_up": outs,
            "fielder_2": catcher.get("home" if top else "away"),
            "n_thruorder_pitcher": faced[pitcher] // 9 + 1,
            "at_bat_number": ab["atBatIndex"] + 1,
        })
        faced[pitcher] += 1
        bases = tuple((m.get(k) or {}).get("id") for k in ("postOnFirst", "postOnSecond", "postOnThird"))
        outs = play.get("count", {}).get("outs", outs)
    df = pd.DataFrame(rows)
    for c in EMPTY:
        df[c] = np.nan
    return df


def final_games(year, month):
    last = calendar.monthrange(year, month)[1]
    d = get_json(SCHEDULE.format(sport=SPORT, a=f"{year}-{month:02d}-01", b=f"{year}-{month:02d}-{last}"))
    return [g["gamePk"] for day in d.get("dates", []) for g in day.get("games", [])
            if g.get("status", {}).get("abstractGameState") == "Final"]


def pull_month(year, month):
    out = RAW / f"AA_{year}_{month:02d}.parquet"
    if out.exists():
        return f"skip {out.name}"
    games = sorted(set(final_games(year, month)))
    parts = [parse_feed(get_json(FEED.format(pk=pk))) for pk in games]
    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    df.to_parquet(out, index=False)
    return f"{out.name}: {len(games)} games, {len(df):,} plate appearances"


def load():
    """All downloaded Double-A plate appearances (empty table if none)."""
    files = sorted(RAW.glob("AA_*.parquet")) if RAW.exists() else []
    parts = [pd.read_parquet(f) for f in files]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(y, m) for y in range(y0, y1 + 1) for m in range(4, 10)]
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(lambda j: pull_month(*j), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
