"""Put minor-league pitchers and hitters into the SAME archetypes as MLB (no new clusters).

The MLB clusters are refit exactly as archetypes.py / batter_archetypes.py do (same data,
same seeds), checked against the saved MLB assignments, and then used to classify each
minor-league player-season from his minor-league pitches (all levels that season pooled).
A player who also played in MLB that season keeps his MLB archetype.

Writes data/processed/{pitcher,batter}_archetypes_minors.parquet.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import archetypes as PA
import batter_archetypes as BA
from prepare_minors import bios

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = PROC / "archetype_models.pkl"


def mlb_models():
    if MODELS.exists():
        return pickle.loads(MODELS.read_bytes())
    p = pd.read_parquet(PROC / "pitches.parquet")
    models = {"pitcher": {}, "batter": {}}
    prof = PA.pitcher_profiles(p)
    saved = pd.read_parquet(PROC / "pitcher_archetypes.parquet").set_index(["pitcher", "game_year"])["archetype"]
    for hand in ["R", "L"]:
        gm, scaler, means = PA.fit_hand(prof, hand)
        sub = prof[prof["p_throws"] == hand]
        Z, _, _ = PA.design_matrix(sub, scaler, means)
        lab = pd.Series([f"{hand}{i + 1:02d}" for i in gm.predict_proba(Z).argmax(1)],
                        index=pd.MultiIndex.from_frame(sub[["pitcher", "game_year"]]))
        agree = (lab == saved.reindex(lab.index)).mean()
        print(f"pitchers {hand}: refit matches saved MLB archetypes for {agree:.2%}")
        assert agree > 0.999, "MLB pitcher clusters did not reproduce"
        models["pitcher"][hand] = (gm, scaler, means)

    bprof = BA.batter_profiles(p)
    saved = pd.read_parquet(PROC / "batter_archetypes.parquet").set_index(["batter", "game_year"])["archetype"]
    for hand in ["R", "L", "S"]:
        sub = bprof[bprof["bats"] == hand]
        fit = sub[sub["pa"] >= BA.MIN_PA_FIT]
        Z, scaler, means = BA.design(fit)
        best = None
        for k in BA.K_RANGE:
            if k * 15 > len(fit):
                break
            from sklearn.mixture import GaussianMixture
            gm = GaussianMixture(k, covariance_type="diag", n_init=4, random_state=BA.SEED).fit(Z)
            bic, smallest = gm.bic(Z), np.bincount(gm.predict(Z), minlength=k).min()
            if smallest >= 15 and (best is None or bic < best[1]):
                best = (k, bic, gm)
        gm = best[2]
        Zs, _, _ = BA.design(sub, scaler, means)
        lab = pd.Series([f"B{hand}{i + 1:02d}" for i in gm.predict_proba(Zs).argmax(1)],
                        index=pd.MultiIndex.from_frame(sub[["batter", "game_year"]]))
        agree = (lab == saved.reindex(lab.index)).mean()
        print(f"batters {hand}: refit matches saved MLB archetypes for {agree:.2%}")
        assert agree > 0.999, "MLB batter clusters did not reproduce"
        models["batter"][hand] = (gm, scaler, means)
    MODELS.write_bytes(pickle.dumps(models))
    return models


def with_bios(prof, id_col):
    b, any_season = bios()
    b = b.rename(columns={"player_id": id_col, "season": "game_year"})
    prof = prof.drop(columns=[c for c in ("name", "height_in", "bats") if c in prof.columns])
    prof = prof.merge(b[[id_col, "game_year", "name", "height_in", "bats"]], on=[id_col, "game_year"], how="left")
    fb = any_season.set_index("player_id")
    for c in ("name", "height_in", "bats"):
        prof[c] = prof[c].fillna(prof[id_col].map(fb[c]))
    return prof


def main():
    models = mlb_models()
    p = pd.read_parquet(PROC / "pitches_minors.parquet")

    # pitchers
    prof = with_bios(PA.pitcher_profiles(p), "pitcher")
    out = []
    for hand in ["R", "L"]:
        gm, scaler, means = models["pitcher"][hand]
        sub = prof[prof["p_throws"] == hand].copy()
        Z, _, _ = PA.design_matrix(sub, scaler, means)
        prob = gm.predict_proba(Z)
        sub["archetype"] = [f"{hand}{i + 1:02d}" for i in prob.argmax(1)]
        sub["fit_prob"] = prob.max(1)
        out.append(sub)
    prof = pd.concat(out, ignore_index=True)
    mlb = pd.read_parquet(PROC / "pitcher_archetypes.parquet").set_index(["pitcher", "game_year"])["archetype"]
    key = pd.MultiIndex.from_frame(prof[["pitcher", "game_year"]])
    prof["mlb_archetype"] = mlb.reindex(key).to_numpy()
    print(f"pitcher-seasons: {len(prof):,}; also in MLB that season: {prof['mlb_archetype'].notna().sum():,}; "
          f"same archetype from minor-league pitches: "
          f"{(prof['archetype'] == prof['mlb_archetype'])[prof['mlb_archetype'].notna() & (prof['n'] >= 300)].mean():.0%} "
          f"(300+ minor-league pitches)")
    prof["archetype"] = prof["mlb_archetype"].fillna(prof["archetype"])
    prof.to_parquet(PROC / "pitcher_archetypes_minors.parquet", index=False)

    # batters (bio handedness filled first: batter_profiles only infers it from 30+ PA)
    bprof = BA.batter_profiles(p)
    bb = with_bios(bprof[["batter", "game_year"]], "batter").set_index(["batter", "game_year"])
    k = pd.MultiIndex.from_frame(bprof[["batter", "game_year"]])
    bprof["height_in"] = bb["height_in"].reindex(k).to_numpy()
    bprof["name"] = bb["name"].reindex(k).to_numpy()
    small = bprof["pa"] < 30
    bprof.loc[small, "bats"] = bb["bats"].reindex(k).to_numpy()[small]
    bprof["bats"] = bprof["bats"].where(bprof["bats"].isin(["R", "L", "S"]), "R")
    out = []
    for hand in ["R", "L", "S"]:
        gm, scaler, means = models["batter"][hand]
        sub = bprof[bprof["bats"] == hand].copy()
        if sub.empty:
            continue
        Z, _, _ = BA.design(sub, scaler, means)
        prob = gm.predict_proba(Z)
        sub["archetype"] = [f"B{hand}{i + 1:02d}" for i in prob.argmax(1)]
        sub["fit_prob"] = prob.max(1)
        out.append(sub)
    bprof = pd.concat(out, ignore_index=True)
    mlb = pd.read_parquet(PROC / "batter_archetypes.parquet").set_index(["batter", "game_year"])
    key = pd.MultiIndex.from_frame(bprof[["batter", "game_year"]])
    bprof["mlb_archetype"] = mlb["archetype"].reindex(key).to_numpy()
    in_mlb = bprof["mlb_archetype"].notna()
    bprof.loc[in_mlb, "bats"] = mlb["bats"].reindex(key).to_numpy()[in_mlb]
    print(f"batter-seasons: {len(bprof):,}; also in MLB that season: {in_mlb.sum():,}")
    bprof["archetype"] = bprof["mlb_archetype"].fillna(bprof["archetype"])
    bprof.to_parquet(PROC / "batter_archetypes_minors.parquet", index=False)
    for c, d in (("pitcher", prof), ("batter", bprof)):
        print(c, "archetype shares (minors):", d["archetype"].value_counts(normalize=True).head(8).round(3).to_dict())


if __name__ == "__main__":
    main()
