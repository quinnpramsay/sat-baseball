"""Combine raw Statcast months into one slim pitch table with derived fields.

Derived:
  pgroup   pitch family (labels changed over time, e.g. sweeper 'ST' only from 2023)
  ivb, hb_arm   induced vertical / arm-side horizontal break in inches (LHP mirrored)
  rel_x_arm     release side toward arm side, feet
Excludes pitches thrown by position players (the SAT doesn't ask joke questions).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "statcast"
OUT = ROOT / "data" / "processed" / "pitches.parquet"

PGROUP = {
    "FF": "FF", "SI": "SI", "FC": "FC",
    "SL": "SL", "ST": "SL", "SV": "SL",
    "CU": "CU", "KC": "CU", "CS": "CU",
    "CH": "OFF", "FS": "OFF", "FO": "OFF", "SC": "OFF",
}

COLS = [
    "game_pk", "game_date", "game_year", "at_bat_number", "pitch_number",
    "batter", "pitcher", "stand", "p_throws", "home_team", "inning_topbot",
    "pitch_type", "release_speed", "release_spin_rate", "release_extension",
    "release_pos_x", "release_pos_z", "pfx_x", "pfx_z", "arm_angle",
    "plate_x", "plate_z", "sz_top", "sz_bot", "zone", "balls", "strikes",
    "outs_when_up", "on_1b", "on_2b", "on_3b", "type", "description", "events",
    "launch_speed", "launch_angle", "hc_x", "hc_y", "bb_type",
    "estimated_woba_using_speedangle", "woba_value", "woba_denom", "launch_speed_angle",
    "delta_run_exp", "bat_speed", "swing_length", "fielder_2", "n_thruorder_pitcher",
    "away_team",
]


def main() -> None:
    files = sorted(RAW.glob("*.parquet"))
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(d[[c for c in COLS if c in d.columns]])
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])

    lefty = df["p_throws"] == "L"
    df["pgroup"] = df["pitch_type"].map(PGROUP)
    df["ivb"] = df["pfx_z"] * 12
    df["hb_arm"] = np.where(lefty, df["pfx_x"], -df["pfx_x"]) * 12
    df["rel_x_arm"] = np.where(lefty, df["release_pos_x"], -df["release_pos_x"])

    players = pd.read_parquet(ROOT / "data" / "raw" / "players.parquet")
    pos = players.rename(columns={"player_id": "pitcher", "season": "game_year"})
    pos = pos[["pitcher", "game_year", "position"]].drop_duplicates(["pitcher", "game_year"])
    df = df.merge(pos, on=["pitcher", "game_year"], how="left")
    pitcher_ok = df["position"].isin(["P", "TWP"]) | df["position"].isna()
    print(f"dropping {(~pitcher_ok).sum():,} pitches by position players")
    df = df[pitcher_ok].drop(columns="position")

    df.to_parquet(OUT, index=False)
    print(df.groupby("game_year").size())


if __name__ == "__main__":
    main()
