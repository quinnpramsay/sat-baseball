"""Optimal section weights for the total score.

The answer key (Graded Contact) and the six section scores are unchanged. Only how
much each section counts in the total is learned, the same way for hitters and
pitchers: starting from the run-value total (which handles the non-linear value of
each section), weights on the total and the six sections are fit so one half of a
player's games (odd/even game_pk) best predicts his ACTUAL wOBA in the other half
(weighted by that half's PA). The total is a projection of true-talent wOBA.

Writes {side}s_{OUT}.csv, {side}_scale_{OUT}.json, halves_{OUT}.csv (cross-validated
weights, so reliability is honest) and section_weights_{OUT}.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from answer_keys import KEYS, TAG

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
BASE = TAG["graded"]
OUT = "v7_graded_weighted"
SEC = KEYS["graded"].sections
REGULAR, COMPLETE, EDGE, MIN_HALF = 300, 100, 25, 100
# Both sides use learned weights (same method for hitters and pitchers, by design).
LEARN = {"hitter": True, "pitcher": True}


def half_woba(pa, side):
    col = "batter" if side == "hitter" else "pitcher"
    g = pa.assign(half=pa["game_pk"] % 2).groupby([col, "game_year", "half"])["woba_value"]
    t = pd.DataFrame({"n": g.size(), "woba": g.mean()}).unstack("half")
    t.columns = [f"{a}_{'ab'[b]}" for a, b in t.columns]
    return t.reset_index().rename(columns={col: "player_id", "game_year": "season"})


def training_rows(h, hw, good):
    """Each player-season gives two examples: half A sections -> half B wOBA, and B -> A."""
    d = h.merge(hw, on=["player_id", "season"])
    d = d[(d["pa_a"] >= MIN_HALF) & (d["pa_b"] >= MIN_HALF)]
    parts = []
    for x, y in (("a", "b"), ("b", "a")):
        X = d[[f"{c}_{x}" for c in FEAT]].to_numpy()
        parts.append(pd.DataFrame(X, columns=FEAT).assign(
            y=good * d[f"woba_{y}"].to_numpy(), w=d[f"n_{y}"].to_numpy(),
            player_id=d["player_id"].to_numpy(), season=d["season"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def fit(t):
    return LinearRegression().fit(t[FEAT], t["y"], sample_weight=t["w"]).coef_


def main():
    pa = pd.read_parquet(PROC / "pa.parquet", columns=["batter", "pitcher", "game_pk", "game_year", "woba_value"])
    halves = pd.read_csv(RES / f"halves_{BASE}.csv")
    report, new_halves = {}, []
    for side in ("hitter", "pitcher"):
        good = 1 if side == "hitter" else -1
        h = halves[halves["side"] == side]
        t = training_rows(h, half_woba(pa, side), good)
        w = fit(t)

        # stability of the weights: refit leaving each season out
        loso = {int(y): np.round(fit(t[t["season"] != y]), 4).tolist()
                for y in sorted(t["season"].unique())}

        # honest halves: weights from other players only (5 folds by player)
        hh = h.reset_index(drop=True).copy()
        # center on one pooled mean: weights differ a little by fold, and uncentered features
        # would give each fold its own constant offset, shared by both halves of a player,
        # which inflates split-half agreement (a test artifact, not real reliability)
        mu = t[FEAT].mean().to_numpy()
        fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(hh["player_id"].unique()))}
        for k in range(5):
            wk = fit(t[t["player_id"].map(fold) != k])
            m = hh["player_id"].map(fold) == k
            for x in ("a", "b"):
                hh.loc[m, f"score_{x}"] = (hh.loc[m, [f"{c}_{x}" for c in FEAT]].to_numpy() - mu) @ wk
        new_halves.append(hh)

        # full-season scores
        ppl = pd.read_csv(RES / f"{side}s_{BASE}.csv")
        info = json.loads((RES / f"{side}_scale_{BASE}.json").read_text())
        pts = info["points_per_sd"]
        if not LEARN[side]:
            w = np.r_[1.0, np.zeros(len(SEC))]
        tot = ppl[FEAT].to_numpy() @ w
        # SEM: run-value total's error (wOBA units) plus the sections' corrections, treated as independent
        sem_val = ppl["score_sem"] * info["sd_regular_value"] / pts
        var = (w[0] * sem_val) ** 2 + ((ppl[[f"se_{s}" for s in SEC]].to_numpy() * w[1:]) ** 2).sum(1)
        reg = ppl["pa"] >= REGULAR
        mu, sd = tot[reg].mean(), tot[reg].std()
        z = (tot - mu) / sd
        new_pts = min(pts, (500 - EDGE) / np.abs(z).max())
        if new_pts < pts:  # keep every measure on one scale
            for s in SEC:
                ppl[f"{s}_score"] = (500 + (ppl[f"{s}_score"] - 500) * new_pts / pts).round()
                ppl[f"{s}_sem"] = (ppl[f"{s}_sem"] * new_pts / pts).round()
        ppl["score"] = (500 + new_pts * z).round()
        ppl["score_sem"] = (new_pts * np.sqrt(var) / sd).round()
        comp = ppl[ppl["pa"] >= COMPLETE]
        ppl["percentile"] = [round(100 * (comp.loc[comp["season"] == y, "score"] < s).mean())
                             for y, s in zip(ppl["season"], ppl["score"])]
        ppl.sort_values(["season", "score"], ascending=[True, False]).to_csv(RES / f"{side}s_{OUT}.csv", index=False)
        sd_val = info["sd_regular_value"]  # spread of talent in wOBA among regulars
        (RES / f"{side}_scale_{OUT}.json").write_text(json.dumps(dict(
            points_per_sd=round(new_pts, 2), sd_regular_value=sd_val,
            points_per_001_value=round(new_pts * 0.001 / sd_val, 2))))
        # effective share of each section in the final total (per SD of section score, regulars)
        r = ppl[ppl["pa"] >= REGULAR]
        eff = LinearRegression().fit(r[[f"{s}_score" for s in SEC]], r["score"]).coef_
        report[side] = dict(learned=LEARN[side], coef=dict(zip(FEAT, np.round(w, 5).tolist())),
                            weights_share=dict(zip(SEC, np.round(np.abs(eff) / np.abs(eff).sum(), 3).tolist())),
                            leave_one_season_out=loso, n_examples=len(t), points_per_sd=round(new_pts, 2))
        print(side, "coef", dict(zip(FEAT, np.round(w, 5))), "pts", round(new_pts, 1))
        for y, c in loso.items():
            print("   without", y, dict(zip(FEAT, c)))
    pd.concat(new_halves).to_csv(RES / f"halves_{OUT}.csv", index=False)
    (RES / f"section_weights_{OUT}.json").write_text(json.dumps(report, indent=1))


# the run-value total (expected wOBA, same units in halves and full seasons), then each
# section's ability on the model's own scale (EB-shrunk theta, population sd = 1)
FEAT = ["value_std_form"] + [f"th_{s}" for s in SEC]

if __name__ == "__main__":
    main()
