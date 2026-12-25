"""Phases 2-5: answer key, IRT calibration, standard test form, 0-1000 scale.

The answer key (how each PA is graded) is chosen with --key; see answer_keys.py.
v1 ("true") = TRUE OUTCOMES split into five sections (a sequential tree):

  contact   strikeout?                         all PAs
  eye       walk / HBP?                        PAs without a strikeout
  power     home run?                          batted balls (incl. HR)
  hitting   hit?                               balls in play (no HR)
  gap       extra-base hit (2B/3B)?            non-HR hits

Hitters' questions  = pitcher archetype x batter side.
Pitchers' questions = batter archetype x pitcher hand.
Each question is also asked somewhere, in some weather: the park (venue, the same in every
season), temperature and wind (weather.py) are part of the question's difficulty.
Environment controls (estimated, then set to neutral): season, base-out state
(24), times through the order, park, temperature, wind, opposing team, catcher and
umpire (env_cols). Pitchers' defense sections also remove their own team's
defense, taken from the hitters' model where it is well identified.

One scale across seasons (EQUATE_KEYS, the official key): a player's consecutive seasons are
linked, so the returning players tie each season to the one before. Each season's average ability is then
measured (not assumed equal), and the season control is left with the environment only.

Composite = expected wOBA on ONE standard form (the league-wide mix of
archetypes, 2021-2026 pooled) at a neutral environment, i.e. every player
"takes the same test".
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import answer_keys as A
from answer_keys import KEYS, TAG
from irt import fit_2pl
from weather import add_question_features

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

OUTCOME = {
    "strikeout": "K", "strikeout_double_play": "K",
    "walk": "BB", "hit_by_pitch": "BB",
    "home_run": "HR", "single": "1B", "double": "2B", "triple": "3B",
    "field_out": "OUT", "force_out": "OUT", "grounded_into_double_play": "OUT",
    "double_play": "OUT", "fielders_choice": "OUT", "fielders_choice_out": "OUT",
    "field_error": "OUT", "sac_fly": "OUT", "sac_fly_double_play": "OUT",
    "triple_play": "OUT",
}  # excluded: intent_walk, sac_bunt(s), catcher_interf, truncated_pa

ROW_COLS = ["batter", "pitcher", "game_year", "h_item", "p_item", "p_throws", "season", "base_out", "tto",
            "park", "temp", "wind", "humid", "fld_team", "bat_team", "catcher", "ump"]

REGULAR = 300        # PA / BF that defines an "average regular" (scale anchor)
COMPLETE = 100       # below this the test is flagged incomplete
# Scoring rule (no_pull.py): a complete test is scored from the player's own answers, with no
# pull toward the average. "No pull" = a prior NO_PULL_SD population sds wide, centred on the
# average; it only matters when a player has no successes at all on a section (e.g. zero
# barrels), where his answers alone would put him at minus infinity. Incomplete tests keep
# the population prior (the pull) and are shown in grey on the site.
NO_PULL_SD = 10.0
SCALE_MID = 500
EDGE = 25            # most extreme player-season (all years) lands this far inside 0/1000
SCALE_SD = None      # points per regular-SD; None = fit to the data (then frozen in README)
N_DRAWS = 300
TAU = {"season": 1.0, "base_out": 1.0, "tto": 1.0, "park": 0.15, "temp": 0.15, "wind": 0.15,
       "humid": 0.15, "opp": 0.15, "catcher": 0.15, "ump": 0.10}
# Keys whose fit links each player's consecutive seasons (one scale across years). Only the
# official key: the answer-key experiments (and their validation) stay single-season, so their
# reliability and stability numbers are not helped by a player's other seasons.
EQUATE_KEYS = {"woba"}


def env_cols(key, s, side, pa=None):
    """Environment blocks of one section -> the column each one reads. The park and weather
    blocks are the question's setting; humidity only when the data has it."""
    cols = {"season": "season", "base_out": "base_out", "tto": "tto",
            "park": "park", "temp": "temp", "wind": "wind",
            "opp": "fld_team" if side == "hitter" else "bat_team"}
    if pa is not None and "humid" in pa:
        cols["humid"] = "humid"
    if s in key.ump_sections:
        cols.update(catcher="catcher", ump="ump")
    return cols


def generic_label(item, side, p_throws):
    """The 'average question' for an opponent whose archetype is unknown (Double-A has no
    pitch tracking): hitters 'R?|L' (a right-hander, batting left), pitchers 'B?|R'."""
    if side == "hitter":
        return f"{str(item)[0]}?|{str(item)[-1]}"
    return f"B?|{p_throws}"


def generic_difficulty(d, f, side):
    """Difficulty of each average question: the mean difficulty of the questions actually
    asked in MLB with the same hands (section rows d, fit f)."""
    item_col = "h_item" if side == "hitter" else "p_item"
    dd = f.d[pd.Index(sorted(set(d[item_col]))).get_indexer(d[item_col])]
    lab = [generic_label(i, side, t) for i, t in zip(d[item_col], d["p_throws"])]
    return pd.Series(dd).groupby(np.asarray(lab)).mean().to_dict()


def season_means(f):
    """{season: that season's average ability, population sd units} from an equated fit
    (all 0 for a fit that is not equated)."""
    fit = f["fit"]
    years = sorted({int(str(p).rsplit("_", 1)[1]) for p in f["persons"]})
    if fit.links is None or len(fit.links) == 0:
        return dict.fromkeys(years, 0.0)
    return dict(zip(years, np.asarray(fit.season_mean, float)))


def season_links(persons):
    """Person labels 'id_year' -> (season index per person, pairs of the same player's
    consecutive seasons)."""
    lab = pd.Series(persons, dtype=str)
    pid, yr = lab.str.rsplit("_", n=1).str[0], lab.str.rsplit("_", n=1).str[1].astype(int)
    years = np.sort(yr.unique())
    season = np.searchsorted(years, yr.to_numpy())
    pos = pd.Series(np.arange(len(lab)), index=pid + "_" + yr.astype(str))
    nxt = (pid + "_" + (yr + 1).astype(str)).map(pos)
    i = np.flatnonzero(nxt.notna().to_numpy())
    return season, np.column_stack([i, nxt.to_numpy()[i].astype(int)]) if len(i) else np.zeros((0, 2), int)


def section_rows(pa: pd.DataFrame, s: str, key) -> pd.DataFrame:
    m, y = key.rows(pa, s)
    m = np.asarray(m, bool)
    d = pa.loc[m, [c for c in ROW_COLS if c in pa]].copy()
    d["y"] = np.asarray(y, float)[m]
    return d


def build_pa() -> pd.DataFrame:
    cols = ["game_pk", "game_year", "batter", "pitcher", "stand", "p_throws", "home_team",
            "away_team", "inning_topbot", "events", "on_1b", "on_2b", "on_3b",
            "outs_when_up", "fielder_2", "n_thruorder_pitcher", "woba_value", "at_bat_number",
            "launch_speed_angle", "estimated_woba_using_speedangle", "delta_run_exp", "bb_type"]
    p = pd.read_parquet(PROC / "pitches.parquet", columns=cols)
    # RE24 of the PA = run-expectancy change over all its pitches (+ runs scored)
    re24 = p.groupby(["game_pk", "at_bat_number"])["delta_run_exp"].sum().rename("re24")
    pa = p[p["events"].notna()].drop(columns="delta_run_exp").join(re24, on=["game_pk", "at_bat_number"])
    pa["outcome"] = pa["events"].map(OUTCOME)
    pa = pa[pa["outcome"].notna()]
    # the fixed wOBA weights every season and level is graded with (answer_keys "woba")
    A.WOBA_WEIGHTS.write_text(json.dumps(A.measure_woba_weights(pa), indent=1))
    print("wOBA weights (MLB, all seasons pooled):", A.woba_weights())
    pa["lsa"] = pa["launch_speed_angle"].astype(float)
    bbe = pa["outcome"].isin(["HR", "1B", "2B", "3B", "OUT"])
    xw = pa["estimated_woba_using_speedangle"].astype(float)
    # xwOBA: batted balls use the EV/LA estimate (actual value if untracked); K/BB actual
    pa["xwoba"] = np.where(bbe & xw.notna(), xw, pa["woba_value"].astype(float))

    pa_arch = pd.read_parquet(PROC / "pitcher_archetypes.parquet")[["pitcher", "game_year", "archetype"]]
    b_arch = pd.read_parquet(PROC / "batter_archetypes.parquet")[["batter", "game_year", "archetype", "bats"]]
    pa = pa.merge(pa_arch.rename(columns={"archetype": "p_arch"}), on=["pitcher", "game_year"], how="left")
    pa = pa.merge(b_arch.rename(columns={"archetype": "b_arch"}), on=["batter", "game_year"], how="left")

    bios = pd.read_parquet(ROOT / "data" / "raw" / "players.parquet")
    pos = bios.drop_duplicates(["player_id", "season"]).set_index(["player_id", "season"])["position"]
    bpos = pos.reindex(pd.MultiIndex.from_arrays([pa["batter"], pa["game_year"]])).to_numpy()
    n0 = len(pa)
    pa = pa[(bpos != "P") & pa["p_arch"].notna() & pa["b_arch"].notna()]
    print(f"PAs kept {len(pa):,} of {n0:,} (dropped pitchers batting / unassigned)")

    ump = pd.read_parquet(ROOT / "data" / "raw" / "umpires.parquet")
    pa = pa.merge(ump, on="game_pk", how="left")
    pa = add_question_features(pa)          # park (venue, every season), temperature, wind
    yr = pa["game_year"].astype(str)
    top = pa["inning_topbot"] == "Top"
    pa["fld_team"] = np.where(top, pa["home_team"], pa["away_team"]) + yr
    pa["bat_team"] = np.where(top, pa["away_team"], pa["home_team"]) + yr
    pa["catcher"] = pa["fielder_2"].astype("Int64").astype(str) + "_" + yr
    pa["ump"] = pa["hp_umpire"].fillna(-1).astype(int).astype(str)
    pa["base_out"] = (pa["on_1b"].notna().astype(int).astype(str) + pa["on_2b"].notna().astype(int).astype(str)
                      + pa["on_3b"].notna().astype(int).astype(str) + pa["outs_when_up"].astype(str))
    pa["tto"] = pa["n_thruorder_pitcher"].clip(upper=3).fillna(1).astype(int)
    pa["season"] = pa["game_year"]
    pa["h_item"] = pa["p_arch"] + "|" + pa["stand"]
    # Pitchers never switch hands, so "type X vs RHP" questions are never asked
    # of lefties and the RHP/LHP tests would be disconnected. Switch hitters
    # always have the platoon edge, so a switch-hitter archetype is the SAME
    # question for both hands: that links the two pitcher tests onto one scale.
    switch = pa["b_arch"].str.startswith("BS")
    pa["p_item"] = np.where(switch, pa["b_arch"], pa["b_arch"] + "|" + pa["p_throws"])
    return pa.reset_index(drop=True)


def codes(s: pd.Series):
    c, u = pd.factorize(s, sort=True)
    return c, u


def fit_side(pa, side, key, offsets=None, equate=False):
    """side='hitter' or 'pitcher'. Returns {section: (fit, person_labels, item_labels, env_labels)}.
    equate: link each player's consecutive seasons (irt.py) so seasons share one scale."""
    person_col = "batter" if side == "hitter" else "pitcher"
    item_col = "h_item" if side == "hitter" else "p_item"
    out = {}
    for s in key.sections:
        d = section_rows(pa, s, key)
        person, plab = codes(d[person_col].astype(str) + "_" + d["game_year"].astype(str))
        item, ilab = codes(d[item_col])
        env, elab = {}, {}
        for b, col in env_cols(key, s, side, pa).items():
            c, u = codes(d[col])
            env[b] = (c, len(u), TAU[b])
            elab[b] = u
        off = None
        if offsets is not None and s in offsets:
            off = d["fld_team"].map(offsets[s]).fillna(0).to_numpy()
        if key.offset is not None:
            m, _ = key.rows(pa, s)
            k_off = key.offset(pa.loc[np.asarray(m, bool)], s)
            if k_off is not None:
                off = k_off if off is None else off + k_off
        season, links = season_links(plab) if equate else (None, None)
        print(f"[{side}] {s}: {len(d):,} rows, {len(plab):,} players, {len(ilab)} questions"
              + (f", {len(links):,} returning-player links" if equate else ""), flush=True)
        f = fit_2pl(d["y"].to_numpy(), person, item, len(plab), len(ilab), env=env,
                    offset=off, outer=25, family=key.family[s], season=season, links=links)
        n = np.bincount(person, minlength=len(plab))
        out[s] = dict(fit=f, persons=plab, items=ilab, env=elab, n=n,
                      generic=generic_difficulty(d, f, side))
    return out


def standard_form(pa, side):
    """League-wide archetype mix (2021-26 pooled): the one test everyone takes."""
    col = "p_arch" if side == "hitter" else "b_arch"
    w = pa[col].value_counts(normalize=True)
    return w


def section_preds(th, fits, items_idx, key):
    """th: {section: theta (n,)}; items_idx: {section: item index (m,)} -> {section: (n,m) mean answer}"""
    P = {}
    for s in key.sections:
        f = fits[s]["fit"]
        idx = items_idx[s]
        eta = f.a[idx][None, :] * th[s][:, None] - f.d[idx][None, :]
        P[s] = eta if (f.family == "gauss" or s in key.raw_eta) else expit(eta)
    return P


def composite(pa, side, fits, people, key):
    """Expected value (wOBA, or runs/PA for re24) on the standard form; SEM by simulation."""
    value = key.make_value(pa)
    SECTIONS = key.sections
    form = standard_form(pa, side)
    arch, fw = form.index.to_numpy(), form.to_numpy()

    def item_index(s, hand_for):
        lab = pd.Index(fits[s]["items"])
        idx = np.empty((len(people), len(arch)), dtype=int)
        for r, h in enumerate(hand_for):
            keys = [f"{a}|{hh}" for a, hh in zip(arch, h)]
            ix = lab.get_indexer(keys)
            bare = ix < 0  # hand-free questions (switch-hitter archetypes)
            if bare.any():
                ix[bare] = lab.get_indexer(arch[bare])
            # unseen (archetype, side) combo -> same archetype, other side
            miss = ix < 0
            if miss.any():
                alt = [f"{a}|{'L' if hh == 'R' else 'R'}" for a, hh in zip(arch[miss], np.asarray(h)[miss])]
                ix[miss] = lab.get_indexer(alt)
            idx[r] = ix
        return idx

    # which side of the plate / which hand for every question on the form
    if side == "hitter":
        p_hand = np.array([a[0] for a in arch])  # pitcher archetype starts with R/L
        hand_for = []
        for b in people["bats"].fillna("R"):
            if b in ("R", "L"):
                hand_for.append(np.full(len(arch), b))
            else:  # switch hitter bats opposite the pitcher
                hand_for.append(np.where(p_hand == "R", "L", "R"))
    else:
        hand_for = [np.full(len(arch), t) for t in people["throws"].fillna("R")]
    hand_for = np.array(hand_for)

    # group people by hand pattern so the index matrix is built once per pattern
    rng = np.random.default_rng(11)
    val = np.zeros(len(people))
    sem = np.zeros(len(people))
    pats = pd.Series(["".join(h) for h in hand_for])
    for pat, rows in pats.groupby(pats).groups.items():
        rows = np.asarray(rows)
        h = hand_for[rows[0]]
        idx = {s: item_index(s, [h])[0] for s in SECTIONS}
        th = {s: people[f"th_{s}"].to_numpy()[rows] for s in SECTIONS}
        se = {s: people[f"se_{s}"].to_numpy()[rows] for s in SECTIONS}
        val[rows] = value(section_preds(th, fits, idx, key)) @ fw
        draws = np.zeros((N_DRAWS, len(rows)))
        for t in range(N_DRAWS):
            thd = {s: th[s] + rng.standard_normal(len(rows)) * se[s] for s in SECTIONS}
            draws[t] = value(section_preds(thd, fits, idx, key)) @ fw
        sem[rows] = draws.std(0)
    return val, sem


def people_table(pa, side, fits, key):
    person_col = "batter" if side == "hitter" else "pitcher"
    pkey = pa[person_col].astype(str) + "_" + pa["game_year"].astype(str)
    base = pa.groupby(pkey).agg(player_id=(person_col, "first"), season=("game_year", "first"),
                               pa=("outcome", "size"))
    for s in key.sections:
        f = fits[s]
        t = pd.DataFrame({f"th_{s}": f["fit"].theta, f"se_{s}": f["fit"].se}, index=f["persons"])
        base = base.join(t)
        base[f"th_{s}"] = base[f"th_{s}"].fillna(0)        # never answered: prior mean
        base[f"se_{s}"] = base[f"se_{s}"].fillna(1)
    bios = pd.read_parquet(ROOT / "data" / "raw" / "players.parquet").drop_duplicates(["player_id", "season"])
    base = base.merge(bios[["player_id", "season", "name", "throws"]], on=["player_id", "season"], how="left")
    if side == "hitter":
        ba = pd.read_parquet(PROC / "batter_archetypes.parquet")[["batter", "game_year", "bats", "archetype"]]
        ba = ba.rename(columns={"batter": "player_id", "game_year": "season", "archetype": "batter_type"})
        base = base.merge(ba, on=["player_id", "season"], how="left")
    else:
        pa_ = pd.read_parquet(PROC / "pitcher_archetypes.parquet")[["pitcher", "game_year", "p_throws", "archetype"]]
        pa_ = pa_.rename(columns={"pitcher": "player_id", "game_year": "season", "archetype": "pitcher_type"})
        base = base.merge(pa_, on=["player_id", "season"], how="left")
        base["throws"] = base["p_throws"].fillna(base["throws"])
    return base


def to_scale(x, ref_mask, sign=1):
    z = sign * (x - x[ref_mask].mean()) / x[ref_mask].std()
    return z


def score_side(pa, side, fits, key, pts=None):
    """pts = scale points per regular-SD. None: fit it so the most extreme
    player-season on ANY measure lands EDGE points inside 0/1000 (no clipping)."""
    ppl = people_table(pa, side, fits, key)
    val, sem = composite(pa, side, fits, ppl, key)
    ppl["value_std_form"] = val
    reg = (ppl["pa"] >= REGULAR).to_numpy()
    good = 1 if side == "hitter" else -1
    mu, sd = val[reg].mean(), val[reg].std()
    z = {"score": good * (val - mu) / sd}
    zse = {"score": sem / sd}
    for s in key.sections:
        th = ppl[f"th_{s}"].to_numpy()
        m, sdv = th[reg].mean(), th[reg].std()
        z[f"{s}_score"] = key.sign[s] * good * (th - m) / sdv
        zse[f"{s}_score"] = ppl[f"se_{s}"].to_numpy() / sdv
    if pts is None:
        pts = SCALE_SD or (SCALE_MID - EDGE) / max(np.abs(v).max() for v in z.values())
    for c in z:
        ppl[c] = (SCALE_MID + pts * z[c]).clip(0, 1000).round()
        sem_col = "score_sem" if c == "score" else c.replace("_score", "_sem")
        ppl[sem_col] = (pts * zse[c]).round()
    ppl["complete_test"] = ppl["pa"] >= COMPLETE
    comp = ppl[ppl["complete_test"]]
    ppl["percentile"] = [round(100 * (comp.loc[comp["season"] == yr, "score"] < sc).mean())
                         for yr, sc in zip(ppl["season"], ppl["score"])]
    scale_info = dict(points_per_sd=round(pts, 2), mean_regular_value=round(mu, 4),
                      sd_regular_value=round(sd, 4), points_per_001_value=round(pts * 0.001 / sd, 2))
    return ppl.sort_values(["season", "score"], ascending=[True, False]), scale_info


def fit_all(pa, key, equate=None):
    equate = key.name in EQUATE_KEYS if equate is None else equate
    hit = fit_side(pa, "hitter", key, equate=equate)
    # own-team defense for pitchers = opponent-team effect from the hitters' model
    offsets = {s: pd.Series(hit[s]["fit"].env["opp"], index=hit[s]["env"]["opp"])
               for s in key.defense_sections}
    pit = fit_side(pa, "pitcher", key, offsets=offsets, equate=equate)
    return hit, pit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="graded", choices=list(KEYS))
    ap.add_argument("--rebuild-pa", action="store_true")
    ap.add_argument("--side", choices=["both", "hitter", "pitcher"], default="both",
                    help="fit one test only (needs a key with no defense sections for pitcher)")
    args = ap.parse_args()
    key, tag = KEYS[args.key], TAG[args.key]
    RES.mkdir(exist_ok=True)
    if args.rebuild_pa or not (PROC / "pa.parquet").exists():
        pa = build_pa()
        pa.to_parquet(PROC / "pa.parquet", index=False)
    pa = pd.read_parquet(PROC / "pa.parquet")

    if args.side == "both":
        hit, pit = fit_all(pa, key)
        todo = (("hitter", hit), ("pitcher", pit))
    else:
        assert args.side == "hitter" or not key.defense_sections
        todo = ((args.side, fit_side(pa, args.side, key, equate=key.name in EQUATE_KEYS)),)
    out = {}
    for side, fits in todo:
        ppl, info = score_side(pa, side, fits, key)
        ppl.to_csv(RES / f"{side}s_{tag}.csv", index=False)
        print(side, info)
        pd.Series(info).to_json(RES / f"{side}_scale_{tag}.json")
        out[side] = fits
        qb, env = [], []
        for s in key.sections:
            f = fits[s]
            qb.append(pd.DataFrame({"section": s, "question": f["items"], "a": f["fit"].a, "d": f["fit"].d}))
            for b, lab in f["env"].items():
                env.append(pd.DataFrame({"section": s, "block": b, "level": lab, "effect": f["fit"].env[b]}))
        pd.concat(qb).to_csv(RES / f"{side}_questions_{tag}.csv", index=False)
        pd.concat(env).to_csv(RES / f"{side}_environment_{tag}.csv", index=False)
    pd.to_pickle(out, PROC / f"fits_{tag}.pkl")


if __name__ == "__main__":
    main()
