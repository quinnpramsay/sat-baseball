"""Official scores (v11): one answer per plate appearance, its wOBA value from fixed weights,
for hitters and pitchers; park and weather in the question; seasons equated through
returning players. No pull for complete tests, and only sections a player's own results can
measure. (v10: xwOBA outcome for hitters, xFIP for pitchers. v9 graded pitchers by xwOBA allowed too.) (v8 was the same rule on Graded Contact's six
sections; with one section there is nothing to weight: the total is expected xwOBA.)

The MLB fit (score.py) estimates every player-season with a population prior, which pulls a
small sample toward the average. The rule here: once a test is complete (score.COMPLETE =
100+ PA or batters faced) there is no pull; the score is the player's own answers. For that
to work, a section has to be measurable from a player's own answers: if a season of his own
results predicts his next season worse than "league average" does, the section is mostly
luck, and only the pull made it look useful. Such sections are dropped (they count as
league average for everyone), not kept with a pull.

  1. Rescore. Every complete test is re-estimated from the player's own answers, with each
     question difficulty and environment effect held at its calibrated value, and a prior
     score.NO_PULL_SD population sds wide (it only matters when a player has no successes at
     all on a section). Incomplete tests keep the fitted, pulled abilities. The rebuild is
     checked first: with the prior the fit used, it must reproduce the fitted abilities.
  2. Section test (same rule for hitters and pitchers). Players with a complete test in season
     t; their answers on each section in their next MLB season are predicted from (a) their
     unpulled ability in t and (b) league average (ability 0, same questions and context).
     A section stays only if (a) has the lower log loss.
  3. Weights, as v7 (section_weights.py): total = w0 * run-value total + sum of w_s * ability
     over the kept sections, fit so one half of a player's games (odd/even game_pk, both
     halves 100+ and scored without the pull) best predicts his ACTUAL wOBA in the other half.
     Honest split-half reliability uses weights from other players (5 folds).
  4. Scale: 500 = average regular (300+), v7's points per regular sd, clipped to 0-1000.

Writes results/{side}s_v8_no_pull.csv, results/official_v8_no_pull.json (the spec official.py
applies), results/halves_v8_no_pull_{side}.csv, results/no_pull_tests.json.
Usage: python src/no_pull.py
"""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression

import minors as M
import official as O
import answer_keys as A
import score as S
import validate_minors as V
from irt import conditional_prior
from irt_bridge import score_persons

SECS = lambda side: O.key(side).sections   # each test has its own answer key (official.py)
RES, PROC = M.RES, M.PROC
OUT = O.TAG
V7 = "v7_graded_weighted"
V8 = "v8_no_pull"
V9 = "v9_official"      # v9: xwOBA outcome for both tests
V10 = "v10_official"    # v10: xwOBA outcome (hitters), xFIP (pitchers)
MIN_HALF = 100


# ------------------------------------------------------------------ 1. rescoring
def row_offsets(pa, fits, side, s):
    """Section rows and, per row, everything in the fitted model except the test-taker."""
    person_col = "batter" if side == "hitter" else "pitcher"
    item_col = "h_item" if side == "hitter" else "p_item"
    f = fits[side][s]
    fit = f["fit"]
    d = S.section_rows(pa, s, O.key(side))
    pidx = pd.Index(f["persons"]).get_indexer(d[person_col].astype(str) + "_" + d["game_year"].astype(str))
    iidx = pd.Index(f["items"]).get_indexer(d[item_col])
    assert (pidx >= 0).all() and (iidx >= 0).all()
    eta = -fit.d[iidx]
    cols = S.env_cols(O.key(side), s, side, pa)
    for b in f["env"]:
        ix = pd.Index(f["env"][b]).get_indexer(d[cols[b]])
        assert (ix >= 0).all()
        eta = eta + fit.env[b][ix]
    if side == "pitcher" and s in O.key(side).defense_sections:  # own defense, from the hitters' model
        h = fits["hitter"][s]
        eta = eta + d["fld_team"].map(pd.Series(h["fit"].env["opp"], index=h["env"]["opp"])).fillna(0).to_numpy()
    if O.key(side).offset is not None:
        m, _ = O.key(side).rows(pa, s)
        k_off = O.key(side).offset(pa.loc[np.asarray(m, bool)], s)
        if k_off is not None:
            eta = eta + np.asarray(k_off, float)
    half = pa.loc[d.index, "game_pk"].to_numpy() % 2
    return d["y"].to_numpy(), eta, pidx, half


def rescore_side(pa, fits, side, check=True):
    """Full seasons: {section: DataFrame(th, se) by person key}. Complete tests unpulled,
    incomplete tests exactly as fitted. Also returns unpulled halves (NaN under MIN_HALF)
    for the weights."""
    person_col = "batter" if side == "hitter" else "pitcher"
    key = pa[person_col].astype(str) + "_" + pa["game_year"].astype(str)
    npa = key.groupby(key).size()
    nhalf = pa.groupby([key, pa["game_pk"] % 2]).size().unstack(fill_value=0)
    full, halves = {}, {}
    for s in SECS(side):
        f = fits[side][s]
        fit, persons = f["fit"], pd.Index(f["persons"])
        a = float(fit.a[0])  # Rasch: one slope = population sd in logits
        y, eta, pidx, half = row_offsets(pa, fits, side, s)
        n = len(persons)
        complete = persons.map(npa).to_numpy() >= S.COMPLETE
        equated = fit.links is not None and len(fit.links) > 0
        # where "average" is: the player's own season's average on an equated fit (score.EQUATE_KEYS)
        centre = fit.season_mean[fit.person_season] * a if equated else np.zeros(n)
        if check and equated:
            # equated fit (irt.py): each player's prior is his season's average and his linked
            # seasons. Given those, the rebuild must reproduce every player.
            t_fit = fit.theta * a
            pm, psd = conditional_prior(fit)
            t0, _ = score_persons(y, eta, pidx, n, pm * a, psd * a, phi=fit.phi, iters=60)
            err = np.abs(t0 - t_fit) / a
            print(f"[{side}] {s}: rebuild reproduces the equated fit (max |diff| {err.max():.4f} sd, "
                  f"99th pct {np.quantile(err, .99):.4f})", flush=True)
            assert np.quantile(err, .99) < 0.025 and err.max() < 0.05
        elif check:
            # The fit updates its prior sd and (within) its dispersion phi after its last pass and
            # stops at L-BFGS tolerance, so its abilities sit at a slightly different prior than
            # the reported one (by -2% to +6%). Recover the prior it effectively used, from its
            # own first-order conditions, and require the rebuild to reproduce every player.
            # Every model term is in the rebuild; complete tests below drop the prior, so the
            # lag does not carry over (with no prior, phi does not move the estimate at all).
            t_fit = fit.theta * a
            gl = np.bincount(pidx, (expit(eta + t_fit[pidx]) - y) / fit.phi, n)
            s_eff = 1 / np.sqrt(-np.sum(gl * t_fit) / np.sum(t_fit ** 2))
            t0, _ = score_persons(y, eta, pidx, n, 0.0, s_eff, phi=fit.phi, iters=60)
            err = np.abs(t0 - t_fit) / a
            print(f"[{side}] {s}: rebuild reproduces the fit (effective prior sd {s_eff / a:.3f} x reported; "
                  f"max |diff| {err.max():.4f} sd, 99th pct {np.quantile(err, .99):.4f})", flush=True)
            assert np.quantile(err, .99) < 0.025 and err.max() < 0.05
        t, se = score_persons(y, eta, pidx, n, centre, np.where(complete, S.NO_PULL_SD * a, a), phi=fit.phi, iters=60)
        # incomplete tests: as fitted, or on an equated fit pulled toward their season's
        # average only (the links set each season's level; other seasons do not move a score)
        th_inc, se_inc = (t / a, se / a) if equated else (fit.theta, fit.se)
        full[s] = pd.DataFrame({"th": np.where(complete, t / a, th_inc),
                                "se": np.where(complete, se / a, se_inc)}, index=persons)
        for h in (0, 1):
            m = half == h
            th_h, se_h = score_persons(y[m], eta[m], pidx[m], n, centre, S.NO_PULL_SD * a, phi=fit.phi, iters=60)
            ok = persons.map(nhalf[h]).fillna(0).to_numpy() >= MIN_HALF
            halves[(s, h)] = pd.DataFrame({"th": np.where(ok, th_h / a, np.nan), "se": np.where(ok, se_h / a, np.nan)},
                                          index=persons)
    return full, halves


def base_people(side):
    """Bio and archetype columns of every MLB player-season (from the published v7 table)."""
    keep = ["player_id", "season", "pa", "name", "throws", "bats", "batter_type", "pitcher_type"]
    p7 = pd.read_csv(RES / f"{side}s_{V7}.csv")
    return p7[[c for c in keep if c in p7.columns]].copy()


def with_abilities(ppl, est, side):
    key = ppl["player_id"].astype(str) + "_" + ppl["season"].astype(str)
    out = ppl.copy()
    for s in SECS(side):
        out[f"th_{s}"] = key.map(est[s]["th"]).to_numpy()
        out[f"se_{s}"] = key.map(est[s]["se"]).to_numpy()
    return out


# ------------------------------------------------------------------ 2. section test
def section_test(mlb, fits, side, unpulled):
    """Next-season log loss per section: own unpulled ability vs league average."""
    th = unpulled[unpulled["pa"] >= S.COMPLETE].copy()
    th.index = th["player_id"].astype(str) + "_" + th["season"].astype(str)
    th = th[[f"th_{s}" for s in SECS(side)]]
    rows = V.mlb_rows_for(mlb, side, set(th.index), season_shift=1)
    out = {}
    for lab, t in (("own", th), ("average", th * 0)):
        _, e = V.predict_rows(rows, fits, side, t, mlb)
        for s in SECS(side):
            y, p, _ = e[s]
            p = np.clip(p, 1e-9, 1 - 1e-9)
            out[(lab, s)] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = {s: dict(logloss_own=round(out[("own", s)], 5), logloss_average=round(out[("average", s)], 5),
                   gain_x1e4=round(1e4 * (out[("average", s)] - out[("own", s)]), 1),
                   keep=bool(out[("own", s)] < out[("average", s)])) for s in SECS(side)}
    return res, len(th), int(rows["pkey_src"].nunique())


# ------------------------------------------------------------------ 3. weights
def half_table(pa, fits, side, ppl, halves, sp_side):
    col = "batter" if side == "hitter" else "pitcher"
    g = pa.assign(half=pa["game_pk"] % 2).groupby([col, "game_year", "half"])["woba_value"]
    hw = pd.DataFrame({"n": g.size(), "woba": g.mean()}).unstack("half")
    hw.columns = [f"{a}_{'ab'[b]}" for a, b in hw.columns]
    hw = hw.reset_index().rename(columns={col: "player_id", "game_year": "season"})
    parts = []
    for h, x in ((0, "a"), (1, "b")):
        est = {s: halves[(s, h)] for s in SECS(side)}
        p = with_abilities(ppl.drop(columns=[c for c in ppl.columns if c.startswith(("th_", "se_"))]), est, side)
        p = p.dropna(subset=[f"th_{s}" for s in SECS(side)]).reset_index(drop=True)
        p = O.prepare(p, side, {side: sp_side})
        val, _ = S.composite(pa, side, fits[side], p, O.key(side))
        p = p.assign(value_std_form=val)
        cols = ["value_std_form"] + [f"th_{s}" for s in sp_side["sections"]]
        parts.append(p[["player_id", "season"] + cols].rename(columns={c: f"{c}_{x}" for c in cols}))
    return parts[0].merge(parts[1], on=["player_id", "season"]).merge(hw, on=["player_id", "season"])


def fit_weights(d, feat, good):
    rows = []
    for x, y in (("a", "b"), ("b", "a")):
        rows.append(pd.DataFrame(d[[f"{c}_{x}" for c in feat]].to_numpy(), columns=feat).assign(
            y=good * d[f"woba_{y}"].to_numpy(), w=d[f"n_{y}"].to_numpy(),
            player_id=d["player_id"].to_numpy(), season=d["season"].to_numpy()))
    t = pd.concat(rows, ignore_index=True)
    fit = lambda tt: LinearRegression().fit(tt[feat], tt["y"], sample_weight=tt["w"]).coef_
    w = fit(t)
    loso = {int(yr): np.round(fit(t[t["season"] != yr]), 5).tolist() for yr in sorted(t["season"].unique())}
    # honest split-half reliability: weights from other players (5 folds by player)
    mu = t[feat].mean().to_numpy()
    fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(d["player_id"].unique()))}
    sc = pd.DataFrame(index=d.index, columns=["a", "b"], dtype=float)
    for k in range(5):
        wk = fit(t[t["player_id"].map(fold) != k])
        m = d["player_id"].map(fold) == k
        for x in ("a", "b"):
            sc.loc[m, x] = (d.loc[m, [f"{c}_{x}" for c in feat]].to_numpy() - mu) @ wk
    return w, loso, float(sc["a"].corr(sc["b"])), len(t)


# ------------------------------------------------------------------ 4. tests
def next_season(mlb, fits, side, tables, official_table):
    """Complete tests in season t -> the same player's next MLB season (100+ both years):
    r of the total score with next season's actual wOBA and xwOBA (works for any version),
    plus the official version's posterior-predictive check (gap and r, xwOBA per PA)."""
    col = "batter" if side == "hitter" else "pitcher"
    nxt = (mlb.assign(xfip=A.xfip_weight(mlb) * A.BF_PER_IP + A.C_FIP)
           .groupby([col, "game_year"]).agg(n=("woba_value", "size"), woba=("woba_value", "mean"),
                                            xwoba=("xwoba", "mean"), xfip=("xfip", "mean")).reset_index())
    nxt["key"] = nxt[col].astype(str) + "_" + (nxt["game_year"] - 1).astype(str)
    nxt = nxt.set_index("key")[["n", "woba", "xwoba", "xfip"]]
    out = []
    for lab, p in tables.items():
        p = p[p["pa"] >= S.COMPLETE].copy()
        p.index = p["player_id"].astype(str) + "_" + p["season"].astype(str)
        j = p.join(nxt, how="inner")
        j = j[j["n"] >= S.COMPLETE]
        r = dict(side=side, group=lab, pairs=int(len(j)),
                 score_r_next_woba=round(float(np.corrcoef(j["score"], j["woba"])[0, 1]), 3),
                 score_r_next_xwoba=round(float(np.corrcoef(j["score"], j["xwoba"])[0, 1]), 3),
                 score_r_next_xfip=round(float(np.corrcoef(j["score"], j["xfip"])[0, 1]), 3))
        if lab == official_table:
            rows = V.mlb_rows_for(mlb, side, set(p.index), season_shift=1)
            v, e = V.predict_rows(rows, fits, side, p[[f"th_{s}" for s in SECS(side)]], mlb)
            pp = V.summarize(rows, v, e, side, lab)
            r.update(gap_in_points=pp["gap_in_points"], player_r_pred_actual=pp["player_r_pred_actual"])
        out.append(r)
    return out


def main():
    # keep the last v10 test results for comparison: no_pull_tests.json is overwritten below
    prev, f10 = RES / "no_pull_tests.json", RES / "no_pull_tests_v10.json"
    if prev.exists() and "version" not in json.loads(prev.read_text()) and not f10.exists():
        prev.rename(f10)
    pa = pd.read_parquet(PROC / "pa.parquet")
    fits = O.load_fits()
    spec, tests = {}, {"version": "v11", "section_test": {}, "weights": {}, "next_season": [], "spread": {}}
    for side in ("hitter", "pitcher"):
        good = 1 if side == "hitter" else -1
        full, halves = rescore_side(pa, fits, side)
        ppl = with_abilities(base_people(side), full, side)
        ppl[[f"th_{s}" for s in SECS(side)]] = ppl[[f"th_{s}" for s in SECS(side)]].fillna(0)   # never answered: average
        ppl[[f"se_{s}" for s in SECS(side)]] = ppl[[f"se_{s}" for s in SECS(side)]].fillna(1)

        st, n_t, n_next = section_test(pa, fits, side, ppl)
        kept = [s for s in SECS(side) if st[s]["keep"]]
        if not kept:
            # a one-section key cannot drop its only section (nothing would be left to score):
            # keep it and record that it fails the test (pitchers' xwOBA allowed, unpulled,
            # predicts next season's answers worse than league average)
            kept = list(SECS(side))
            st["kept_anyway"] = True
        tests["section_test"][side] = dict(sections=st, player_seasons=n_t, with_next_season=n_next)
        print(side, "section test:", {s: (st[s]["gain_x1e4"], st[s]["keep"]) for s in SECS(side)}, "kept:", kept, flush=True)

        sp = dict(sections=kept)
        d = half_table(pa, fits, side, ppl, halves, sp)
        if len(kept) == 1:
            # one section: the total IS the expected answer per PA on the standard test (xwOBA,
            # or xFIP weight per batter faced; higher is better for hitters, lower for
            # pitchers); nothing to weight
            feat = ["value_std_form"]
            w, loso = np.array([float(good)]), {}
            rel, n_ex = float(d["value_std_form_a"].corr(d["value_std_form_b"])), int(len(d))
        else:
            feat = ["value_std_form"] + [f"th_{s}" for s in kept]
            w, loso, rel, n_ex = fit_weights(d, feat, good)
        sp["coef"] = dict(zip(feat, np.round(w, 6).tolist()))
        h7 = pd.read_csv(RES / f"halves_{V7}.csv")
        h7 = h7[(h7["side"] == side) & (h7["pa_a"] >= MIN_HALF) & (h7["pa_b"] >= MIN_HALF)]
        f8, f9, f10 = (RES / f"no_pull_tests_v{v}.json" for v in (8, 9, 10))   # kept for comparison (optional)
        t8 = json.loads(f8.read_text())["weights"][side] if f8.exists() else {"split_half_r_v8": None}
        t9 = json.loads(f9.read_text())["weights"][side] if f9.exists() else {"split_half_r": None}
        t10 = json.loads(f10.read_text())["weights"][side] if f10.exists() else {"split_half_r": None}
        tests["weights"][side] = dict(coef=sp["coef"], leave_one_season_out=loso, examples=n_ex,
                                      split_half_r=round(rel, 3), halves=int(len(d)),
                                      split_half_r_v8=t8["split_half_r_v8"], split_half_r_v9=t9["split_half_r"],
                                      split_half_r_v10=t10["split_half_r"],
                                      split_half_r_v7=round(float(h7["score_a"].corr(h7["score_b"])), 3))
        d.assign(side=side).to_csv(RES / f"halves_{OUT}_{side}.csv", index=False)
        print(side, "weights", sp["coef"], "split-half r", round(rel, 3), flush=True)

        # scale: 500 = average regular, v7's points per regular sd
        prep = O.prepare(ppl, side, {side: sp})
        val, sem = S.composite(pa, side, fits[side], prep, O.key(side))
        prep["value_std_form"] = val
        reg = (prep["pa"] >= S.REGULAR).to_numpy()
        tot = prep[feat].to_numpy() @ w
        sp["mean_regular_total"], sp["sd_regular_total"] = float(tot[reg].mean()), float(tot[reg].std())
        sp["points_per_sd"] = json.loads((RES / f"{side}_scale_{V7}.json").read_text())["points_per_sd"]
        sp["section_mean"] = {s: float(prep.loc[reg, f"th_{s}"].mean()) for s in kept}
        sp["section_sd"] = {s: float(prep.loc[reg, f"th_{s}"].std()) for s in kept}
        spec[side] = sp
        (RES / f"official_{OUT}.json").write_text(json.dumps(spec, indent=1))   # summarize() reads it
        new = O.apply(prep, sem, side, {side: sp})
        for c in new:
            prep[c] = new[c].to_numpy()
        prep["complete_test"] = prep["pa"] >= S.COMPLETE
        comp = prep[prep["complete_test"]]
        prep["percentile"] = [round(100 * (comp.loc[comp["season"] == yr, "score"] < sc).mean())
                              for yr, sc in zip(prep["season"], prep["score"])]
        prep = prep.sort_values(["season", "score"], ascending=[True, False])
        prep.to_csv(RES / f"{side}s_{OUT}.csv", index=False)

        p7 = pd.read_csv(RES / f"{side}s_{V7}.csv")
        old = lambda t: pd.read_csv(RES / f"{side}s_{t}.csv") if (RES / f"{side}s_{t}.csv").exists() else p7
        p8, p9, p10 = old(V8), old(V9), old(V10)
        vers = {"v7": p7, "v8": p8, "v9": p9, "v10": p10, "v11": prep}
        j = p7[["player_id", "season", "name", "pa"]]
        for v, t in vers.items():
            j = j.merge(t[["player_id", "season", "score"]].rename(columns={"score": f"score_{v}"}), on=["player_id", "season"])
        spread = {}
        for lo, hi in ((100, 200), (200, 300), (300, 500), (500, 10_000)):
            m = (j["pa"] >= lo) & (j["pa"] < hi)
            spread[f"{lo}-{hi if hi < 10_000 else ''}"] = dict(
                n=int(m.sum()), **{f"sd_{v}": round(float(j.loc[m, f"score_{v}"].std()), 1) for v in vers},
                at_0_or_1000_v11=int(((j.loc[m, "score_v11"] <= 0) | (j.loc[m, "score_v11"] >= 1000)).sum()),
                r_v10_v11=round(float(j.loc[m, "score_v10"].corr(j.loc[m, "score_v11"])), 3))
        tests["spread"][side] = spread
        print(side, json.dumps(spread), flush=True)
        c = j[j["pa"] >= S.COMPLETE].assign(diff=lambda x: x["score_v11"] - x["score_v10"])
        print(c.reindex(c["diff"].abs().sort_values(ascending=False).index).head(8).to_string(index=False), flush=True)

        # for the testing page: every version predicting the next season
        off = "v11 (official): wOBA, park and weather in the question, seasons equated, no pull at 100+"
        res = next_season(pa, fits, side, {"v7: Graded Contact, six sections, pulled": p7,
                                           "v8: Graded Contact, kept sections, no pull at 100+": p8,
                                           "v9: xwOBA outcome for both, no pull at 100+": p9,
                                           f"v10: {'xwOBA outcome' if side == 'hitter' else 'xFIP'}, no pull at 100+": p10,
                                           off: prep}, off)
        tests["next_season"] += res
        for r in res:
            print(json.dumps(r), flush=True)

    (RES / f"official_{OUT}.json").write_text(json.dumps(spec, indent=1))
    (RES / "no_pull_tests.json").write_text(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
