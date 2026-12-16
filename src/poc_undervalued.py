"""Proof of concept: can the aptitude score find undervalued players?

No hindsight: every flag uses season t only; the check is season t+1.

  implied_t   wOBA the aptitude score implies (calibrated on all regulars in t)
  gap_t       implied_t - actual_t   (+ = results understated skill = undervalued)
  park        home-park factor (wOBA at home / wOBA on the road for the same team;
              all six seasons pooled per park, so one season's luck doesn't leak in)
  moved       primary team in t+1 differs from t (trade or free agency)

Questions:
  1. Do undervalued players' actual results rise the next season (and overvalued fall),
     beyond plain regression to the mean and beyond the public xwOBA "luck" gap?
  2. Do undervalued players who MOVED to a better situation rebound more?
  3. Forecasting a mover's next season in his NEW park: aptitude + new park vs his
     raw wOBA.
Pitchers use wOBA allowed (lower = better), so "better situation" = a more
pitcher-friendly park.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
import official as O  # noqa: E402
TAG = sys.argv[1] if len(sys.argv) > 1 else O.TAG   # the official scores
MIN = 300
rng = np.random.default_rng(7)


def park_factors(pa):
    """Per home park: wOBA in its home games / wOBA in the same team's road games."""
    home = pa.groupby("home_team")["woba_value"].mean()
    road = pa.groupby("away_team")["woba_value"].mean()
    return (home / road).rename("pf")


def team_defense(pa):
    """Fielding team-season: mean (actual - expected) wOBA on batted balls. + = the defense
    (and luck) turned batted balls into MORE damage than expected: bad for its pitchers."""
    bbe = pa[pa["outcome"].isin(["HR", "1B", "2B", "3B", "OUT"]) & pa["lsa"].notna()]
    return (bbe["woba_value"] - bbe["xwoba"]).groupby(bbe["fld_team"]).mean().rename("dfn")


def seasons(pa, side, pf):
    col = "batter" if side == "hitter" else "pitcher"
    team_col = "bat_team" if side == "hitter" else "fld_team"
    pa = pa.assign(team=pa[team_col].str[:-4])
    g = pa.groupby([col, "game_year"])
    t = pd.DataFrame({
        "n": g.size(), "woba": g["woba_value"].mean(), "xwoba": g["xwoba"].mean(),
        "team": g["team"].agg(lambda s: s.value_counts().index[0]),
        "teams": g["team"].nunique(),
    }).reset_index().rename(columns={col: "player_id", "game_year": "season"})
    t["pf"] = t["team"].map(pf)
    return t


def boot_mean(x, B=2000):
    x = np.asarray(x)
    if len(x) < 5:
        return np.nan, np.nan
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def ols(X, y):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, X @ b


def main():
    pa = pd.read_parquet(PROC / "pa.parquet", columns=[
        "batter", "pitcher", "game_year", "bat_team", "fld_team", "home_team", "away_team",
        "woba_value", "xwoba", "outcome", "lsa", "bb_type"])
    pf = park_factors(pa)
    out = {"tag": TAG, "park_factors": pf.round(3).to_dict()}
    lists = {}
    for side in ("hitter", "pitcher"):
        good = 1 if side == "hitter" else -1          # sign so that + = better for the player
        sc = pd.read_csv(RES / f"{side}s_{TAG}.csv")[["player_id", "season", "name", "score"]]
        raw = seasons(pa, side, pf)
        d = sc.merge(raw, on=["player_id", "season"])
        d = d[d["n"] >= MIN].copy()
        # implied wOBA from the score, calibrated per season (score -> actual among regulars)
        d["implied"] = np.nan
        for y, g in d.groupby("season"):
            b, fit = ols([g["score"]], g["woba"].to_numpy())
            d.loc[g.index, "implied"] = fit
        d["gap"] = good * (d["implied"] - d["woba"])        # + = undervalued
        d["xgap"] = good * (d["xwoba"] - d["woba"])          # public "unlucky" signal

        nxt = raw[["player_id", "season", "n", "woba", "team", "pf"]].copy()
        nxt["season"] -= 1
        j = d.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))
        j = j[j["n_next"] >= MIN].copy()
        j["moved"] = j["team"] != j["team_next"]
        j["delta"] = good * (j["woba_next"] - j["woba"])    # + = got better
        # situation change: + = moved to a park that helps this player
        j["park_gain"] = good * (j["pf_next"] - j["pf"])
        lg = j.groupby("season")["woba"].transform("mean")
        j["mean_gap"] = good * (lg - j["woba"])             # plain regression to the mean
        # pitchers' defense situation, no hindsight: both teams' defense measured in season t
        dfn = team_defense(pa)
        j["dfn"] = (j["team"] + j["season"].astype(str)).map(dfn)
        j["dfn_new"] = (j["team_next"] + j["season"].astype(str)).map(dfn)
        j["dfn_gain"] = j["dfn"] - j["dfn_new"]              # + = moved to a better defense

        # --- 1. does the gap predict next-season change beyond the baselines?
        y = j["delta"].to_numpy()
        res = {}
        for name, cols in {"regression to the mean only": ["mean_gap"],
                           "public xwOBA luck gap": ["mean_gap", "xgap"],
                           "aptitude gap": ["mean_gap", "gap"],
                           "aptitude + xwOBA": ["mean_gap", "xgap", "gap"]}.items():
            b, fit = ols([j[c] for c in cols], y)
            res[name] = dict(r2=round(1 - np.var(y - fit) / np.var(y), 3),
                             coef={c: round(v, 3) for c, v in zip(cols, b[1:])})
        # bootstrap the R2 gain of aptitude over the best baseline, resampling players
        uniq = j["player_id"].unique()
        rows = pd.Series(np.arange(len(j))).groupby(j["player_id"].to_numpy()).apply(np.array)
        gains = []
        for _ in range(1000):
            idx = np.concatenate(rows.loc[uniq[rng.integers(0, len(uniq), len(uniq))]].to_numpy())
            jj = j.iloc[idx]; yy = jj["delta"].to_numpy()
            _, f0 = ols([jj["mean_gap"], jj["xgap"]], yy)
            _, f1 = ols([jj["mean_gap"], jj["xgap"], jj["gap"]], yy)
            gains.append(np.var(yy - f0) / np.var(yy) - np.var(yy - f1) / np.var(yy))
        res["aptitude adds over xwOBA + regression (R2 gain)"] = dict(
            value=round(float(np.mean(gains)), 3), lo=round(float(np.percentile(gains, 2.5)), 3),
            hi=round(float(np.percentile(gains, 97.5)), 3))

        # --- 2. undervalued / overvalued groups, movers vs stayers, better vs worse situation
        q = j["gap"].quantile([0.2, 0.8])
        j["group"] = np.select([j["gap"] >= q[0.8], j["gap"] <= q[0.2]], ["undervalued", "overvalued"], "middle")
        grp = []
        for gname in ("undervalued", "overvalued"):
            g = j[j["group"] == gname]
            for lab, m in (("all", np.ones(len(g), bool)), ("stayed", ~g["moved"]), ("moved", g["moved"]),
                           ("moved to a better park", g["moved"] & (g["park_gain"] > 0.01)),
                           ("moved to a worse park", g["moved"] & (g["park_gain"] < -0.01))) + (
                           (("moved to a better defense", g["moved"] & (g["dfn_gain"] > 0.005)),
                            ("moved to a worse defense", g["moved"] & (g["dfn_gain"] < -0.005)))
                           if side == "pitcher" else ()):
                x = g[m]
                lo, hi = boot_mean(x["delta"])
                grp.append(dict(group=gname, who=lab, n=int(len(x)), gap=round(x["gap"].mean(), 4),
                                change=round(x["delta"].mean(), 4), lo=round(lo, 4) if lo == lo else None,
                                hi=round(hi, 4) if hi == hi else None,
                                closed=round(x["delta"].mean() / x["gap"].mean(), 2) if len(x) else None))

        # --- 3. forecasting movers in their new park
        mv = j[j["moved"]].copy()
        lgn = mv.groupby("season")["woba_next"].transform("mean")
        # (a) raw: next = this year's wOBA; (b) raw regressed; (c) aptitude, then
        # (d) aptitude adjusted for half his games in the new park instead of the old one
        b_raw, f_raw = ols([mv["woba"]], mv["woba_next"].to_numpy())
        b_apt, f_apt = ols([mv["implied"]], mv["woba_next"].to_numpy())
        park_adj = mv["implied"] * (1 + (mv["pf_next"] - mv["pf"]) / 2)
        b_par, f_par = ols([park_adj], mv["woba_next"].to_numpy())
        mae = lambda f: round(float(np.mean(np.abs(mv["woba_next"] - f))) * 1000, 2)
        fc = {"same wOBA as last year": mae(mv["woba"]),
              "last year's wOBA, regressed": mae(f_raw),
              "aptitude score": mae(f_apt),
              "aptitude score + new park": mae(f_par),
              "n_movers": int(len(mv))}

        out[side] = dict(n=int(len(j)), n_moved=int(j["moved"].sum()), prediction=res,
                         groups=grp, forecast_movers_mae_points_of_woba=fc)
        if side == "hitter":
            # known blind spot: groundball hitters (often fast) vs fly-ball hitters, how much more
            # they beat their score-implied wOBA the next year (top vs bottom fifth of GB rate)
            bip = pa[pa["bb_type"].notna()]
            gb = (bip["bb_type"] == "ground_ball").groupby([bip["batter"], bip["game_year"]]).mean()
            j["gb"] = gb.reindex(pd.MultiIndex.from_arrays([j["player_id"], j["season"]])).to_numpy()
            beat = j["woba_next"] - j["implied"]
            q = j["gb"].quantile([0.2, 0.8])
            hi, lo = beat[j["gb"] >= q[0.8]].to_numpy(), beat[j["gb"] <= q[0.2]].to_numpy()
            bs = [hi[rng.integers(0, len(hi), len(hi))].mean() - lo[rng.integers(0, len(lo), len(lo))].mean()
                  for _ in range(2000)]
            out[side]["groundball_blind_spot"] = dict(value=round(float(hi.mean() - lo.mean()), 4),
                                                      lo=round(float(np.percentile(bs, 2.5)), 4),
                                                      hi=round(float(np.percentile(bs, 97.5)), 4), n=int(len(hi)))
        keep = ["player_id", "name", "season", "team", "team_next", "n", "score", "woba", "implied", "gap",
                "xgap", "woba_next", "delta", "moved", "pf", "pf_next", "dfn", "dfn_new"]
        lists[side] = j.sort_values("gap", ascending=False)[keep]
        lists[side].to_csv(RES / f"poc_{side}_{TAG}.csv", index=False)
    (RES / f"poc_undervalued_{TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "park_factors"}, indent=1, default=float))


if __name__ == "__main__":
    main()
