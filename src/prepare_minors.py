"""Minor-league pitches: same slim table and derived fields as prepare.py, plus `level`.

Levels on disk: AAA (Triple-A); A (Single-A FSL) if downloaded. Only Triple-A is scored (minors.MINOR_LEVELS).
Bios: minor-league rosters first, MLB bios as a fallback (rehab assignments, call-ups).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import COLS, PGROUP

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "pitches_minors.parquet"


def bios():
    """One row per player-season: minor-league roster bio, else MLB bio."""
    mi = pd.read_parquet(RAW / "players_minors.parquet")
    ml = pd.read_parquet(RAW / "players.parquet")
    b = pd.concat([mi, ml], ignore_index=True).drop_duplicates(["player_id", "season"])
    # a player missing from both lists that season: his bio from the nearest season
    any_season = pd.concat([mi, ml]).sort_values("season", ascending=False).drop_duplicates("player_id")
    return b, any_season


def main() -> None:
    files = sorted((RAW / "statcast_minors").glob("*.parquet"))
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(d[[c for c in COLS + ["level"] if c in d.columns]])
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    for c in ["release_speed", "release_spin_rate", "release_extension", "release_pos_x", "release_pos_z",
              "pfx_x", "pfx_z", "arm_angle", "plate_x", "plate_z", "launch_speed", "launch_angle",
              "estimated_woba_using_speedangle", "woba_value", "launch_speed_angle", "delta_run_exp"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    lefty = df["p_throws"] == "L"
    df["pgroup"] = df["pitch_type"].map(PGROUP)
    df["ivb"] = df["pfx_z"] * 12
    df["hb_arm"] = np.where(lefty, df["pfx_x"], -df["pfx_x"]) * 12
    df["rel_x_arm"] = np.where(lefty, df["release_pos_x"], -df["release_pos_x"])

    b, _ = bios()
    pos = b.rename(columns={"player_id": "pitcher", "season": "game_year"})[["pitcher", "game_year", "position"]]
    df = df.merge(pos, on=["pitcher", "game_year"], how="left")
    pitcher_ok = df["position"].isin(["P", "TWP"]) | df["position"].isna()
    print(f"dropping {(~pitcher_ok).sum():,} pitches by position players")
    df = df[pitcher_ok].drop(columns="position")

    df.to_parquet(OUT, index=False)
    print(df.groupby(["level", "game_year"]).agg(pitches=("game_pk", "size"), games=("game_pk", "nunique")))


if __name__ == "__main__":
    main()
