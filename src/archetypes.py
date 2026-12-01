"""Phase 1: the question bank. Cluster pitcher-seasons into archetypes.

A batter's "question" is a pitch from an archetype (e.g. "RHP, 6'3, high slot,
97 mph riding fastball + sweeper"), not from one specific pitcher.

Clusters are fit on 2021-2026 pooled so every season shares the same question
bank (this is what lets scores be equated across years). Righties and lefties
are clustered separately.

Feature blocks (each block gets equal total weight so pitch mix can't drown out
delivery, etc.):
  delivery   height, release height, release side, extension, arm angle
  mix        share of FF / SI / FC / SL / CU / OFF
  fastball   primary fastball velo, spin, IVB, arm-side break
  breaking   primary breaker velo gap to FB, spin, IVB, arm-side break
  offspeed   offspeed velo gap to FB, IVB, arm-side break
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

GROUPS = ["FF", "SI", "FC", "SL", "CU", "OFF"]
MIN_PITCHES_FIT = 300      # pitcher-seasons used to define clusters
K_RANGE = range(6, 41, 2)
SEED = 7

BLOCKS = {
    "delivery": ["height_in", "rel_z", "rel_x_arm", "extension", "arm_angle"],
    "mix": [f"use_{g}" for g in GROUPS],
    "fastball": ["fb_velo", "fb_spin", "fb_ivb", "fb_hb"],
    "breaking": ["br_gap", "br_spin", "br_ivb", "br_hb"],
    "offspeed": ["off_gap", "off_ivb", "off_hb"],
}
FEATURES = [f for b in BLOCKS.values() for f in b]


def pitcher_profiles(p: pd.DataFrame) -> pd.DataFrame:
    p = p[p["pgroup"].notna()]
    key = ["pitcher", "game_year", "p_throws"]
    base = p.groupby(key).agg(
        n=("pgroup", "size"),
        rel_z=("release_pos_z", "mean"),
        rel_x_arm=("rel_x_arm", "mean"),
        extension=("release_extension", "mean"),
        arm_angle=("arm_angle", "mean"),
    )
    mix = pd.crosstab([p["pitcher"], p["game_year"], p["p_throws"]], p["pgroup"], normalize="index")
    mix = mix.reindex(columns=GROUPS, fill_value=0).add_prefix("use_")
    by = p.groupby(key + ["pgroup"]).agg(
        velo=("release_speed", "mean"), spin=("release_spin_rate", "mean"),
        ivb=("ivb", "mean"), hb=("hb_arm", "mean"), cnt=("pgroup", "size"),
    ).reset_index()

    def primary(groups):
        sub = by[by["pgroup"].isin(groups)].sort_values("cnt", ascending=False)
        return sub.drop_duplicates(key).set_index(key)

    fb = primary(["FF", "SI"])
    fb_any = primary(["FF", "SI", "FC"])  # cutter-only guys
    fb = fb.combine_first(fb_any)
    br = primary(["SL", "CU"])
    off = primary(["OFF"])

    prof = base.join(mix)
    prof["fb_velo"], prof["fb_spin"] = fb["velo"], fb["spin"]
    prof["fb_ivb"], prof["fb_hb"] = fb["ivb"], fb["hb"]
    prof["br_gap"] = fb["velo"] - br["velo"]
    prof["br_spin"], prof["br_ivb"], prof["br_hb"] = br["spin"], br["ivb"], br["hb"]
    prof["off_gap"] = fb["velo"] - off["velo"]
    prof["off_ivb"], prof["off_hb"] = off["ivb"], off["hb"]
    prof = prof.reset_index()

    bios = pd.read_parquet(ROOT / "data" / "raw" / "players.parquet")
    bios = bios.rename(columns={"player_id": "pitcher", "season": "game_year"})
    prof = prof.merge(bios[["pitcher", "game_year", "name", "height_in"]]
                      .drop_duplicates(["pitcher", "game_year"]),
                      on=["pitcher", "game_year"], how="left")
    return prof


def design_matrix(prof: pd.DataFrame, scaler=None, means=None):
    X = prof[FEATURES].copy()
    if means is None:
        means = X.mean()
    X = X.fillna(means)  # pitch not thrown -> average shape; usage=0 says it's absent
    if scaler is None:
        scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    w = np.concatenate([[1 / np.sqrt(len(f))] * len(f) for f in BLOCKS.values()])
    return Z * w, scaler, means


def fit_hand(prof: pd.DataFrame, hand: str):
    fit = prof[(prof["p_throws"] == hand) & (prof["n"] >= MIN_PITCHES_FIT)]
    Z, scaler, means = design_matrix(fit)
    best, rows = None, []
    for k in K_RANGE:
        gm = GaussianMixture(k, covariance_type="diag", n_init=4, random_state=SEED).fit(Z)
        bic = gm.bic(Z)
        smallest = np.bincount(gm.predict(Z), minlength=k).min()
        rows.append((k, bic, smallest))
        if smallest >= 15 and (best is None or bic < best[1]):
            best = (k, bic, gm)
    print(hand, pd.DataFrame(rows, columns=["k", "bic", "smallest"]).to_string(index=False))
    return best[2], scaler, means


def describe(prof: pd.DataFrame) -> pd.DataFrame:
    g = prof.groupby("archetype")
    summ = g[FEATURES].mean().round(3)
    summ.insert(0, "pitcher_seasons", g.size())
    summ.insert(1, "pitches", g["n"].sum())
    ex = (prof[prof["game_year"] == prof["game_year"].max()]
          .sort_values("fit_prob", ascending=False)
          .groupby("archetype")["name"].apply(lambda s: ", ".join(s.head(4))))
    summ["examples_latest"] = ex
    return summ


def main() -> None:
    p = pd.read_parquet(PROC / "pitches.parquet")
    prof = pitcher_profiles(p)
    out = []
    for hand in ["R", "L"]:
        gm, scaler, means = fit_hand(prof, hand)
        sub = prof[prof["p_throws"] == hand].copy()
        Z, _, _ = design_matrix(sub, scaler, means)
        prob = gm.predict_proba(Z)
        sub["archetype"] = [f"{hand}{i + 1:02d}" for i in prob.argmax(1)]
        sub["fit_prob"] = prob.max(1)
        out.append(sub)
    prof = pd.concat(out, ignore_index=True)
    prof.to_parquet(PROC / "pitcher_archetypes.parquet", index=False)
    summ = describe(prof[prof["n"] >= MIN_PITCHES_FIT])
    summ.to_csv(RES / "archetypes.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ)


if __name__ == "__main__":
    main()
