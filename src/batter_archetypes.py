"""Batter archetypes: the questions on the PITCHERS' test.

Mirror of the pitcher archetypes. Batter-seasons are clustered on swing
*process*, not results, using features measured in every season 2021-2026
(bat-tracking only exists from 2024, so it is left out to keep years comparable).
Clustered separately for right, left and switch hitters.

Features:
  build      height
  approach   chase rate, in-zone swing rate
  contact    whiff rate
  damage     average and 90th-percentile exit velocity
  shape      average launch angle, ground-ball rate, pull rate
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip",
          "hit_into_play", "foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
MIN_PA_FIT = 150
K_RANGE = range(4, 31, 2)
SEED = 7

BLOCKS = {
    "build": ["height_in"],
    "approach": ["chase", "zswing"],
    "contact": ["whiff"],
    "damage": ["ev_avg", "ev90"],
    "shape": ["la_avg", "gb_rate", "pull_rate"],
}
FEATURES = [f for b in BLOCKS.values() for f in b]


def batter_profiles(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["swing"] = p["description"].isin(SWINGS)
    p["whiff_"] = p["description"].isin(WHIFFS)
    p["inzone"] = p["zone"].between(1, 9)
    p["outzone"] = p["zone"].between(11, 14)
    bbe = p["type"].eq("X") & p["launch_speed"].notna()
    # spray angle: positive = pull side for the batter
    ang = np.degrees(np.arctan2(p["hc_x"] - 125.42, 198.27 - p["hc_y"]))
    p["pull"] = np.where(p["stand"] == "R", ang < -15, ang > 15)

    key = ["batter", "game_year"]
    p["o_sw"] = p["outzone"] & p["swing"]
    p["z_sw"] = p["inzone"] & p["swing"]
    p["is_r"] = p["stand"] == "R"
    s = p.groupby(key).agg(pa=("events", "count"), o=("outzone", "sum"), o_sw=("o_sw", "sum"),
                           z=("inzone", "sum"), z_sw=("z_sw", "sum"), sw=("swing", "sum"),
                           wh=("whiff_", "sum"), stand_r=("is_r", "mean"))
    prof = pd.DataFrame({
        "pa": s["pa"],
        "chase": s["o_sw"] / s["o"].replace(0, np.nan),
        "zswing": s["z_sw"] / s["z"].replace(0, np.nan),
        "whiff": s["wh"] / s["sw"].replace(0, np.nan),
        "stand_r": s["stand_r"],
    })
    b = p[bbe].groupby(key)
    prof["ev_avg"] = b["launch_speed"].mean()
    prof["ev90"] = b["launch_speed"].quantile(0.9)
    prof["la_avg"] = b["launch_angle"].mean()
    p["gb"] = p["launch_angle"] < 10
    b = p[bbe].groupby(key)
    prof["gb_rate"] = b["gb"].mean()
    prof["pull_rate"] = b["pull"].mean()
    prof = prof.reset_index()

    bios = pd.read_parquet(ROOT / "data" / "raw" / "players.parquet")
    bios = bios.rename(columns={"player_id": "batter", "season": "game_year"})
    prof = prof.merge(bios[["batter", "game_year", "name", "height_in", "bats"]]
                      .drop_duplicates(["batter", "game_year"]),
                      on=["batter", "game_year"], how="left")
    # trust what they actually did at the plate over the bio
    inferred = np.select([prof["stand_r"] > 0.95, prof["stand_r"] < 0.05], ["R", "L"], "S")
    prof["bats"] = np.where(prof["pa"] >= 30, inferred, prof["bats"].fillna(pd.Series(inferred)))
    return prof


def design(prof, scaler=None, means=None):
    X = prof[FEATURES].copy()
    means = X.mean() if means is None else means
    X = X.fillna(means)
    scaler = StandardScaler().fit(X) if scaler is None else scaler
    w = np.concatenate([[1 / np.sqrt(len(f))] * len(f) for f in BLOCKS.values()])
    return scaler.transform(X) * w, scaler, means


def main() -> None:
    p = pd.read_parquet(PROC / "pitches.parquet")
    prof = batter_profiles(p)
    out = []
    for hand in ["R", "L", "S"]:
        sub = prof[prof["bats"] == hand].copy()
        fit = sub[sub["pa"] >= MIN_PA_FIT]
        Z, scaler, means = design(fit)
        best, rows = None, []
        for k in K_RANGE:
            if k * 15 > len(fit):
                break
            gm = GaussianMixture(k, covariance_type="diag", n_init=4, random_state=SEED).fit(Z)
            bic, smallest = gm.bic(Z), np.bincount(gm.predict(Z), minlength=k).min()
            rows.append((k, round(bic), smallest))
            if smallest >= 15 and (best is None or bic < best[1]):
                best = (k, bic, gm)
        print(hand, rows)
        Zs, _, _ = design(sub, scaler, means)
        prob = best[2].predict_proba(Zs)
        sub["archetype"] = [f"B{hand}{i + 1:02d}" for i in prob.argmax(1)]
        sub["fit_prob"] = prob.max(1)
        out.append(sub)
    prof = pd.concat(out, ignore_index=True)
    prof.to_parquet(PROC / "batter_archetypes.parquet", index=False)

    q = prof[prof["pa"] >= MIN_PA_FIT]
    summ = q.groupby("archetype")[FEATURES].mean().round(3)
    summ.insert(0, "batter_seasons", q.groupby("archetype").size())
    summ["examples_latest"] = (q[q["game_year"] == q["game_year"].max()]
                             .sort_values("fit_prob", ascending=False)
                             .groupby("archetype")["name"].apply(lambda s: ", ".join(s.head(4))))
    summ.to_csv(RES / "batter_archetypes.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ)


if __name__ == "__main__":
    main()
