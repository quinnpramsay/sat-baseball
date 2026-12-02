"""Compare the four answer keys on the same players.

Tests (players with 300+ PA/BF; pitchers' correlations sign-flipped so higher = better):
  reliability   odd vs even games, Spearman-Brown full season (both halves 150+)
  stability     r(score year t, score year t+1)
  predict       r(score year t, ACTUAL next-season result) for three targets:
                wOBA, xwOBA and RE24 per PA. Each key is "home field" for one target,
                so the average over the three is the fair summary.
  park          r(score, home-park run environment); closer to 0 is fairer

Every difference vs v1 (true outcomes) and vs raw season xwOBA, plus contact vs expected,
gets a 95% bootstrap CI
(players resampled, all of a player's seasons together).
Writes results/comparison.csv and results/comparison_diffs.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from answer_keys import TAG as KEY_TAG

TAG = {**KEY_TAG, "ensemble": "v6_ensemble", "weighted": "v7_graded_weighted"}
KEYS = list(TAG)  # every graded version, including the score-average ensemble

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
MIN = 300
B = 2000
rng = np.random.default_rng(2026)
TARGETS = {"t_woba": "wOBA", "t_xwoba": "xwOBA", "t_re24": "RE24/PA"}  # t_ avoids clashing with key names


def raw(pa, side):
    col = "batter" if side == "hitter" else "pitcher"
    g = pa.groupby([col, "game_year"])
    home = pa[pa["inning_topbot"] == ("Bot" if side == "hitter" else "Top")]
    t = pd.DataFrame({"n": g.size(), "t_woba": g["woba_value"].mean(), "t_xwoba": g["xwoba"].mean(),
                      "t_re24": g["re24"].mean(),
                      "home_park": home.groupby([col, "game_year"])["park"].agg(lambda s: s.mode().iat[0])})
    return t.reset_index().rename(columns={col: "player_id", "game_year": "season"})


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def boot(fn, players):
    """fn(idx) -> dict of metric values; returns (point, samples).
    Cluster bootstrap: resample PLAYERS (all of a player's seasons together), since one
    player's seasons are not independent."""
    players = np.asarray(players)
    uniq, inv = np.unique(players, return_inverse=True)
    rows_of = pd.Series(np.arange(len(players))).groupby(inv).apply(np.array).to_numpy()
    point = fn(np.arange(len(players)))
    samples = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        samples.append(fn(np.concatenate(rows_of[pick])))
    return point, pd.DataFrame(samples)


def main():
    pa = pd.read_parquet(PROC / "pa.parquet")
    park_env = pa.groupby("park")["woba_value"].mean()
    rows, diffs = [], []
    for side in ("hitter", "pitcher"):
        sign = 1 if side == "hitter" else -1
        r = raw(pa, side)
        sc = r.copy()
        for k in KEYS:
            s = pd.read_csv(RES / f"{side}s_{TAG[k]}.csv")[["player_id", "season", "score"]]
            sc = sc.merge(s.rename(columns={"score": k}), on=["player_id", "season"], how="left")
        nxt = sc[["player_id", "season", "n"] + list(TARGETS) + list(KEYS)].copy()
        nxt["season"] -= 1
        yy = sc.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))
        yy = yy[(yy["n"] >= MIN) & (yy["n_next"] >= MIN)].dropna(subset=list(KEYS)).reset_index(drop=True)
        pk = sc[sc["n"] >= MIN].dropna(subset=list(KEYS)).copy()
        pk["env"] = pk["home_park"].map(park_env)
        pk = pk.dropna(subset=["env"]).reset_index(drop=True)

        # --- year-to-year metrics (bootstrap over player-season pairs)
        def yfn(idx):
            d = yy.iloc[idx]
            out = {}
            for k in KEYS:
                out[(k, "stability")] = corr(d[k], d[f"{k}_next"])
                for t in TARGETS:
                    out[(k, f"predict {t[2:]}")] = sign * corr(d[k], d[f"{t}_next"])
                out[(k, "predict avg")] = np.mean([out[(k, f"predict {t[2:]}")] for t in TARGETS])
            for t in TARGETS:  # raw-stat baselines: same stat this year
                rk = f"raw {t[2:]}"
                out[(rk, "stability")] = corr(d[t], d[f"{t}_next"])
                for t2 in TARGETS:
                    out[(rk, f"predict {t2[2:]}")] = corr(d[t], d[f"{t2}_next"])
                out[(rk, "predict avg")] = np.mean([out[(rk, f"predict {t2[2:]}")] for t2 in TARGETS])
            return out
        pt, smp = boot(yfn, yy["player_id"])

        # --- park fairness
        def pfn(idx):
            d = pk.iloc[idx]
            out = {(k, "park r"): sign * corr(d[k], d["env"]) for k in KEYS}
            for t in TARGETS:
                out[(f"raw {t[2:]}", "park r")] = corr(d[t], d["env"])
            return out
        ppt, psmp = boot(pfn, pk["player_id"])
        pt.update(ppt)
        smp = pd.concat([smp, psmp], axis=1)

        # --- split-half reliability (common players present in every key's halves)
        hv = None
        for k in KEYS:
            h = pd.read_csv(RES / f"halves_{TAG[k]}.csv")
            h = h[(h["side"] == side) & (h["pa_a"] >= MIN / 2) & (h["pa_b"] >= MIN / 2)]
            h = h[["player_id", "season", "score_a", "score_b"]].rename(
                columns={"score_a": f"{k}_a", "score_b": f"{k}_b"})
            hv = h if hv is None else hv.merge(h, on=["player_id", "season"])
        hv = hv.reset_index(drop=True)

        def hfn(idx):
            d = hv.iloc[idx]
            out = {}
            for k in KEYS:
                rr = corr(d[f"{k}_a"], d[f"{k}_b"])
                out[(k, "reliability")] = 2 * rr / (1 + rr)
            return out
        hpt, hsmp = boot(hfn, hv["player_id"])
        pt.update(hpt)
        smp = pd.concat([smp, hsmp], axis=1)

        n_of = {"reliability": len(hv), "park r": len(pk)}
        for (who, metric), v in pt.items():
            lo, hi = np.percentile(smp[(who, metric)], [2.5, 97.5])
            rows.append(dict(side=side, measure=who, metric=metric, value=v, lo=lo, hi=hi,
                             n=n_of.get(metric, len(yy))))
            for base in ("true", "expected", "contact", "graded", "raw xwoba"):
                if who not in KEYS or who == base:
                    continue
                if base == "expected" and who not in ("contact", "graded", "ensemble"):
                    continue
                if base == "contact" and who not in ("graded", "ensemble", "weighted"):
                    continue
                if base == "graded" and who != "weighted":
                    continue
                if (base, metric) not in pt:  # raw stats have no split-half refit
                    continue
                if metric == "park r":  # fairness: smaller |r| is better
                    dv = np.abs(smp[(who, metric)]) - np.abs(smp[(base, metric)])
                    p0 = abs(v) - abs(pt[(base, metric)])
                else:
                    dv = smp[(who, metric)] - smp[(base, metric)]
                    p0 = v - pt[(base, metric)]
                dlo, dhi = np.percentile(dv, [2.5, 97.5])
                diffs.append(dict(side=side, key=who, vs=base, metric=metric, diff=p0, lo=dlo, hi=dhi))
    res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    res.to_csv(RES / "comparison.csv", index=False)
    dif.to_csv(RES / "comparison_diffs.csv", index=False)
    piv = res[res["measure"].isin(KEYS)].pivot_table(index=["side", "metric"], columns="measure", values="value")
    print(piv[[k for k in KEYS if k in piv.columns]].round(3).to_string())
    print(dif.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
