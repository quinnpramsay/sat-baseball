"""Does a minor-league score mean the same thing as an MLB score?

Posterior-predictive tests: take a player's minor-league score (sections on the MLB
scale), predict what he should do on the MLB test he actually took (the real MLB
questions, parks and situations), and compare with what happened.

  1. Held-out bridge players (same season). Bridge players are split into 5 folds by
     player. For each fold the link is recalibrated WITHOUT that fold's MLB data, the
     fold is scored from its minor-league plate appearances only, and those scores
     predict the same players' MLB plate appearances that season.
  2. Call-ups (next season). Minor-league-only seasons predict the player's MLB plate
     appearances the next season. Baseline for aging and regression: MLB players' MLB
     scores predicting their own next MLB season.
  3. Naive link, for contrast: score the minor-league plate appearances as if they were
     MLB ones (same questions, no bridge, MLB prior).

Every score is put through the official rule's section set first (official.prepare: sections
that are mostly luck count as average), so each test checks the scores as published. The
official scoring prior is "rule" (complete tests unpulled, incomplete tests pulled toward the
MLB average, as for MLB scores); "mlb", "level_age" and "flat" are for comparison.

Calibration-in-the-large: observed / expected for each section (K, BB, barrels ...)
and observed minus expected xwOBA per PA. A posterior mean predicts honestly even when
call-ups are chosen on minor-league results, because the score already conditions on
those results.

Writes results/validation_minors.json and results/minors_holdout_scores.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import minors as M
import official as O
import score as S
from irt_bridge import score_persons

RES, PROC = M.RES, M.PROC
FOLDS = 5
PRIORS = ("rule", "mlb", "level_age", "flat")  # rule = official (see minors.score_side)
MIN_PA = 20  # bridge player-season: at least this many PA (BF) in MLB and in the minors


def row_eta(rows, fits, side, th):
    """Linear predictor per MLB row and section for given section abilities (std units)."""
    out = {}
    for s in O.key(side).sections:
        f = fits[side][s]
        fit, env = f["fit"], f["env"]
        item_col = "h_item" if side == "hitter" else "p_item"
        ix = M.item_index(f["items"], rows[item_col].to_numpy())
        eta = fit.a[0] * th[s] - fit.d[np.where(ix < 0, 0, ix)]
        opp_col = "fld_team" if side == "hitter" else "bat_team"
        cols = {"season": "season", "base_out": "base_out", "tto": "tto", "park": "park", "opp": opp_col}
        if s in O.key(side).ump_sections:
            cols.update(catcher="catcher", ump="ump")
        for b, c in cols.items():
            eta = eta + M.lookup(env[b], fit.env[b], rows[c])
        out[s] = eta
    return out


def predict_rows(rows, fits, side, scores, mlb):
    """Expected answers for each section and expected value (xwOBA scale) per MLB row.
    Uses every section in `scores` as given (no_pull.section_test needs that); main() passes
    official.prepare()d scores."""
    th = {s: rows["pkey_src"].map(scores[f"th_{s}"]).astype(float).fillna(0).to_numpy() for s in O.key(side).sections}
    eta = row_eta(rows, fits, side, th)
    P = {s: (eta[s] if s in O.key(side).raw_eta else expit(eta[s])) for s in O.key(side).sections}
    value = O.key(side).make_value(mlb)(P)
    exp = {}
    L = M._class_logit(mlb)
    for s in O.key(side).sections:
        m, y = O.key(side).rows(rows, s)
        m = np.asarray(m, bool)
        if s == "within":
            p = expit(rows["lsa"].map(M.CLASS_OF).map(L).fillna(0).to_numpy() + eta[s])
        else:
            p = expit(eta[s])
        exp[s] = (np.asarray(y, float)[m], p[m], rows.loc[m, "pkey_src"].to_numpy())
    return value, exp


def summarize(rows, value, exp, side, label):
    good = 1 if side == "hitter" else -1
    out = {"group": label, "side": side, "players": int(rows["pkey_src"].nunique()), "pa": int(len(rows))}
    # the test's own answer per PA: xwOBA for hitters, xFIP weight per batter faced for pitchers
    K = O.key(side)
    actual = np.asarray(K.make_value(rows)({s: np.asarray(K.rows(rows, s)[1], float) for s in K.sections}), float)
    ok = np.isfinite(actual)
    out["value_actual"] = round(float(actual[ok].mean()), 4)
    out["value_pred"] = round(float(np.mean(value[ok])), 4)
    out["value_obs_minus_exp"] = round(out["value_actual"] - out["value_pred"], 4)
    actual = np.where(ok, actual, np.asarray(value))
    # player-level: predicted vs actual answer per PA, weighted by MLB PA
    g = pd.DataFrame({"p": rows["pkey_src"].to_numpy(), "a": actual, "e": value}).groupby("p")
    t = pd.DataFrame({"n": g.size(), "a": g["a"].mean(), "e": g["e"].mean()})
    t = t[t["n"] >= 50]
    if len(t) > 5:
        w = t["n"]
        cov = np.cov(t["a"], t["e"], aweights=w)
        out["player_r_pred_actual"] = round(float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])), 3)
        out["players_50pa"] = int(len(t))
    for s in O.key(side).sections:
        y, p, _ = exp[s]
        if s == "within":
            out[f"{s}_obs_minus_exp_xw"] = round(float(y.mean() * KEY_XW - p.mean() * KEY_XW), 4) if len(y) else None
        else:
            out[f"{s}_obs_over_exp"] = round(float(y.sum() / p.sum()), 3) if p.sum() > 0 else None
    # in scale points: the official total is the expected answer per PA, so points per unit =
    # points per regular sd / regulars' sd of the total
    sp = O.spec()[side]
    out["gap_in_points"] = round(good * out["value_obs_minus_exp"] * sp["points_per_sd"] / sp["sd_regular_total"], 1)
    return out


KEY_XW = 2.1


def mlb_rows_for(mlb, side, pkeys, season_shift=0):
    person_col = "batter" if side == "hitter" else "pitcher"
    r = mlb.copy()
    r["pkey"] = r[person_col].astype(str) + "_" + r["game_year"].astype(str)
    r["pkey_src"] = r[person_col].astype(str) + "_" + (r["game_year"] - season_shift).astype(str)
    return r[r["pkey_src"].isin(pkeys)].reset_index(drop=True)


def naive_scores(mi, fits, side):
    """Minor-league PAs scored as if they were MLB PAs: MLB questions and environment
    blocks that exist in MLB only, no bridge, MLB prior N(0, 1)."""
    person_col = "batter" if side == "hitter" else "pitcher"
    out = {}
    class_L = M._class_logit(pd.read_parquet(PROC / "pa.parquet", columns=["outcome", "lsa", "xwoba"]))
    for s in O.key(side).sections:
        f = fits[side][s]
        m, y = O.key(side).rows(mi, s)
        m = np.asarray(m, bool)
        d = mi[m]
        off, ok = M.fixed_offset(d, f, side, s, np.zeros(len(d), bool), class_L)
        pk = d[person_col].astype(str) + "_" + d["game_year"].astype(str)
        lab = pd.Index(sorted(set(pk)))
        a = float(f["fit"].a[0])
        eff, _ = score_persons(np.asarray(y, float)[m][ok], off[ok], lab.get_indexer(pk[ok]), len(lab),
                               0.0, a, phi=f["fit"].phi if O.key(side).family[s] == "quasi" else 1.0)
        out[f"th_{s}"] = pd.Series(eff / a, index=lab)
    return pd.DataFrame(out).fillna(0)


def split_half_minors(mi, cal, side, prior):
    """Within-level calibration for ALL minor-league players: score from one half of a
    player's games (odd/even game_pk), predict the other half at the same level."""
    out_rows = []
    for s in O.key(side).sections:
        c = cal[side][s]
        r = c["rows"][~c["is_mlb"]].copy()
        r["half"] = r["gpk"] % 2
        for h in (0, 1):
            tr, te = r[r["half"] == h], r[r["half"] != h]
            sub = mi.assign(_k=mi[("batter" if side == "hitter" else "pitcher")].astype(str) + "_"
                            + mi["game_year"].astype(str))
            ppl = M.score_side(sub[sub["game_pk"] % 2 == h], {side: {s: dict(c, rows=tr, is_mlb=np.zeros(len(tr), bool))}},
                               side, prior=prior, sections=[s])
            key = ppl["player_id"].astype(str) + "_" + ppl["season"].astype(str) + "|" + ppl["level"]
            th = pd.Series(ppl[f"th_{s}"].to_numpy() * c["a"], index=key)
            eff = (te["pkey"] + "|" + te["level"]).map(th)
            ok = eff.notna().to_numpy()
            p = expit(te["rest"].to_numpy()[ok] + eff.to_numpy()[ok])
            out_rows.append(pd.DataFrame({"s": s, "y": te["y"].to_numpy()[ok], "p": p,
                                          "who": (te["pkey"] + "|" + te["level"]).to_numpy()[ok]}))
    d = pd.concat(out_rows)
    res = {"group": f"minors split-half (all players), prior={prior}", "side": side,
           "players": int(d["who"].nunique()), "pa": int((d["s"] == "contact").sum())}
    for s in O.key(side).sections:
        x = d[d["s"] == s]
        if s == "within":
            res[f"{s}_obs_minus_exp_xw"] = round(float((x["y"].mean() - x["p"].mean()) * KEY_XW), 4)
        else:
            res[f"{s}_obs_over_exp"] = round(float(x["y"].sum() / x["p"].sum()), 3)
        # mean log loss: lower = better predictions of the other half
        ll = -np.mean(x["y"] * np.log(x["p"]) + (1 - x["y"]) * np.log(1 - x["p"]))
        res[f"{s}_logloss"] = round(float(ll), 5)
    return res


def main_level_scores(ppl):
    """One minor-league score per player-season: the level with the most PA."""
    p = ppl.sort_values("pa", ascending=False).drop_duplicates(["player_id", "season"])
    p.index = p["player_id"].astype(str) + "_" + p["season"].astype(str)
    return p


def main():
    mlb, mi, fits = M.load()
    results, holdout_scores = [], []
    for side in ("hitter", "pitcher"):
        col = "batter" if side == "hitter" else "pitcher"
        n_ml = mlb.groupby([col, "game_year"]).size()
        n_mi = mi.groupby([col, "game_year"]).size()
        both = n_ml.to_frame("ml").join(n_mi.rename("mi"), how="inner")
        both = both[(both["ml"] >= MIN_PA) & (both["mi"] >= MIN_PA)]
        bridge_keys = [f"{a}_{b}" for a, b in both.index]
        ids = np.array(sorted({k.split("_")[0] for k in bridge_keys}))
        fold_of = dict(zip(np.random.default_rng(1).permutation(ids), np.arange(len(ids)) % FOLDS))
        print(f"{side}: {len(bridge_keys):,} bridge player-seasons ({MIN_PA}+ PA at both)", flush=True)

        # 1. held-out bridge players (one recalibration per fold; every prior scored from it)
        cache = PROC / f"minors_holdout_{side}.pkl"
        parts = pd.read_pickle(cache) if cache.exists() else None
        for k in ([] if parts is not None else range(FOLDS)):
            parts = parts or {p: [] for p in PRIORS}
            hold = frozenset(x for x in bridge_keys if fold_of[x.split("_")[0]] == k)
            cal = {side: {s: M.calibrate(mlb, mi, fits, side, s, holdout=hold, verbose=False) for s in O.key(side).sections}}
            for p in PRIORS:
                ppl = main_level_scores(M.score_side(mi, cal, side, prior=p))
                parts[p].append(ppl.loc[ppl.index.isin(list(hold))])
            print(f"  fold {k}: {len(hold)} held out", flush=True)
        if not cache.exists():
            pd.to_pickle(parts, cache)
        for p in PRIORS:
            ho = pd.concat(parts[p])
            if p == "rule":
                holdout_scores.append(ho.assign(side=side))
            rows = mlb_rows_for(mlb, side, set(ho.index))
            v, e = predict_rows(rows, fits, side, O.prepare(ho, side), mlb)
            results.append(summarize(rows, v, e, side, f"held-out bridge players, bridged score, prior={p}"))

        # same players, naive link
        nv = naive_scores(mi, fits, side)
        nv = nv.loc[nv.index.isin(ho.index)]
        r2 = rows[rows["pkey_src"].isin(nv.index)].reset_index(drop=True)
        v, e = predict_rows(r2, fits, side, O.prepare(nv, side), mlb)
        results.append(summarize(r2, v, e, side, "held-out bridge players, naive score (no bridge)"))

        # same players, their own official MLB score (in-sample ceiling: same PAs that are predicted)
        off = pd.read_csv(RES / f"{side}s_{M.MLB_OFFICIAL}.csv")
        f_mlb = off.set_index(off["player_id"].astype(str) + "_" + off["season"].astype(str))[
            [f"th_{s}" for s in O.key(side).sections]].fillna(0)
        r3 = rows[rows["pkey_src"].isin(f_mlb.index)].reset_index(drop=True)
        v, e = predict_rows(r3, fits, side, O.prepare(f_mlb, side), mlb)
        results.append(summarize(r3, v, e, side, "same players, their own MLB score (in-sample)"))

        # 2. call-ups: minor-league-only season t -> MLB season t+1, with the full calibration
        cal_full = pd.read_pickle(PROC / f"bridge_{M.OUT_TAG}.pkl")
        in_mlb = {f"{a}_{b}" for a, b in n_ml.index}
        nxt = n_ml.rename("n1").reset_index()
        nxt["src"] = nxt[col].astype(str) + "_" + (nxt["game_year"] - 1).astype(str)
        earned = set(nxt.loc[nxt["n1"] >= 150, "src"])   # 150+ PA/BF in MLB the next season
        nv_all = naive_scores(mi, fits, side)
        for p in PRIORS:
            full = main_level_scores(M.score_side(mi, cal_full, side, prior=p))
            callups = full[~full.index.isin(in_mlb)]
            rows_c = mlb_rows_for(mlb, side, set(callups.index), season_shift=1)
            v, e = predict_rows(rows_c, fits, side, O.prepare(callups, side), mlb)
            results.append(summarize(rows_c, v, e, side, f"call-ups: minors-only season -> next MLB season, prior={p}"))
            # selection-matched: call-ups who EARN a bigger role (150+ next season)
            sel = callups[callups.index.isin(earned)]
            rows_s = rows_c[rows_c["pkey_src"].isin(sel.index)].reset_index(drop=True)
            v, e = predict_rows(rows_s, fits, side, O.prepare(sel, side), mlb)
            results.append(summarize(rows_s, v, e, side, f"call-ups who earn 150+ next season, prior={p}"))
        nv = nv_all.loc[nv_all.index.isin(callups.index)]
        rows_n = rows_c[rows_c["pkey_src"].isin(nv.index)].reset_index(drop=True)
        v, e = predict_rows(rows_n, fits, side, O.prepare(nv, side), mlb)
        results.append(summarize(rows_n, v, e, side, "call-ups, naive score (no bridge)"))
        # baselines: MLB part-timers' official MLB score -> next MLB season (all, and those who earn 150+).
        # Teams pick both these and call-ups on more than one season of information.
        small300 = {f"{a}_{b}" for (a, b), n in n_ml.items() if n < S.REGULAR}
        base = f_mlb.loc[f_mlb.index.isin(small300)]
        rows_b = mlb_rows_for(mlb, side, set(base.index), season_shift=1)
        v, e = predict_rows(rows_b, fits, side, O.prepare(base, side), mlb)
        results.append(summarize(rows_b, v, e, side, "baseline: MLB part-timers' MLB score -> next MLB season"))
        small150 = {f"{a}_{b}" for (a, b), n in n_ml.items() if n < 150}
        base = f_mlb.loc[f_mlb.index.isin(small150) & f_mlb.index.isin(earned)]
        rows_b = mlb_rows_for(mlb, side, set(base.index), season_shift=1)
        v, e = predict_rows(rows_b, fits, side, O.prepare(base, side), mlb)
        results.append(summarize(rows_b, v, e, side, "baseline: MLB part-timers (<150) who earn 150+ next season"))
        # 3. within the minors, every player: odd-numbered games predict even-numbered games and back
        for p in PRIORS:
            results.append(split_half_minors(mi, cal_full, side, p))
        (RES / "validation_minors.json").write_text(json.dumps(results, indent=1))
        for r in [r for r in results if r["side"] == side]:
            print(json.dumps(r), flush=True)

    (RES / "validation_minors.json").write_text(json.dumps(results, indent=1))
    pd.concat(holdout_scores).to_csv(RES / "minors_holdout_scores.csv")
    print(pd.DataFrame(results)[["side", "group", "players", "pa", "value_actual", "value_pred",
                                 "value_obs_minus_exp", "gap_in_points", "player_r_pred_actual",
                                 ] + [f"{s}_obs_over_exp" for s in O.key(side).sections]].to_string())


if __name__ == "__main__":
    main()
