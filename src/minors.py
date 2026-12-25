"""Minor-league scores on the MLB 0-1000 scale, linked through bridge players.

The questions are the same as in MLB (pitcher archetypes for hitters, hitter archetypes
for pitchers), with the same answer keys (official.key: xwOBA outcome for hitters, xFIP for pitchers). What differs in the minors:

  * the opponents are weaker than an MLB pitcher (or hitter) of the same archetype, and
  * the environment differs (ball, parks, automated strike zone in Triple-A).

Both are measured through BRIDGE PLAYERS, the journeymen who play in MLB and the minors
in the same season:

  * a bridge OPPONENT is a calibrated question. On the hitters' test, a pitcher who also
    pitched in MLB that season has his own difficulty, measured against MLB hitters whose
    scores are known. When he faces Triple-A hitters, his difficulty is already known, so
    those hitters can be measured against him. (And on the pitchers' test, the same for
    hitters who also hit in MLB.)
  * a bridge TEST-TAKER (a hitter on the hitters' test) brings his MLB evidence with him;
    how he does against minor-league pitchers measures how hard those pitchers are.

One model per section and side (the CALIBRATION step):

  logit P = [MLB part, fixed]  -d[question] + season + base-out + times-through-order
                               (+ MLB park, team, catcher, umpire on MLB rows)
          + player             test-taker's ability (MLB evidence enters as a pseudo-observation)
          + opponent           that pitcher's (hitter's) own difficulty vs his archetype
          + level-season       Triple-A environment that year
          + minor-league park, opposing team, catcher, umpire

In calibration, players' priors are centered on the average of their main level and age band
(MLB players: the MLB population), and opponents' priors on their level's average, so the
level parameters are not pulled toward MLB.

Then the SCORING step: every minor-league player-season gets one Triple-A score, from his
Triple-A plate appearances only, with everything else held at the calibrated values. The
rule is the MLB one (score.NO_PULL_SD): a complete test (100+ PA or batters faced) is scored
from the player's own answers with no pull toward the average; an incomplete test is pulled
toward the MLB average. The same answers give the same score in Triple-A or MLB
(OFFICIAL_PRIOR; validate_minors.py compares it with level+age, MLB-only and almost-no prior
on held-out bridge players and call-ups). Bridge players therefore get a Triple-A score that
can be checked against their MLB score. The composite, section weights and 0-1000 scale are
the MLB ones, unchanged.

Triple-A (2022-) and Double-A are linked. Double-A has no pitch tracking (Savant covers
Triple-A and the Single-A Florida State League only), but the wOBA answer key needs only how
each plate appearance ended, which the MLB Stats API play-by-play has (download_aa.py).
Double-A opponents have no archetype from their own data: a pitcher (hitter) who was tracked
in Triple-A or MLB that season keeps that archetype; anyone else is asked the "average
question" for his hand (score.generic_difficulty), and his own difficulty (the opponent
block) does the rest. Double-A is tied to the scale through players who also played in
Triple-A or MLB that season, so it is linked AA -> AAA -> MLB in one model.

Park and weather: each minor-league park has its own effect (estimated here); temperature
and wind keep their MLB values (the same physics at every level).

Writes results/{side}s_minors_{TAG}.csv and data/processed/bridge_{TAG}.pkl.
Usage: python src/minors.py [--rebuild-pa]     (validation: src/validate_minors.py)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import download_aa
import official as O
import score as S
from answer_keys import CLASS_OF, KEYS, TAG, _class_logit
from irt import likelihood_part
from irt_bridge import Block, fit_bridge, score_persons
from prepare_minors import bios
from weather import add_question_features

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
OUT_TAG = "minors_v11"               # answer keys and MLB fits per test: official.key / load_fits
MLB_OFFICIAL = O.TAG                 # official MLB scores (no_pull.py): percentiles are against these
MINOR_LEVELS = ["AAA", "AA"]
UNTRACKED = {"AA"}                   # no pitch tracking: archetypes borrowed, else the average question
LEVELS = ["MLB"] + MINOR_LEVELS
LEVEL_NAME = {"AAA": "Triple-A", "AA": "Double-A", "MLB": "MLB"}
TAU_M = {"lvl": 1.0, "park": 0.15, "opp_team": 0.15, "def_team": 0.15, "catcher": 0.15, "ump": 0.10}
SHARED_ENV = {"season", "base_out", "tto", "temp", "wind", "humid"}   # MLB values used at every level
NO_TRACKING_KEYS = {"woba"}          # answer keys that grade a PA without batted-ball tracking
# Players' priors: the average of their level AND age. A 22-year-old in Triple-A is usually a
# prospect, a 30-year-old usually is not; call-ups are picked partly on things the test cannot
# see, and age carries much of that. Band edges (season age, as of June 30):
AGE_EDGES = {"AAA": [22, 23, 24, 25, 26, 27, 29],   # <=22, 23 ... 28-29, 30+
             "AA": [21, 22, 23, 24, 25, 26, 28]}    # <=21, 22 ... 27-28, 29+
DEFAULT_AGE = {"AAA": 25, "AA": 23}
# "rule": complete tests unpulled, incomplete pulled toward the MLB average (as in MLB).
# Chosen 2026-12-15; the MLB prior for incomplete tests from the bridge-player tests.
OFFICIAL_PRIOR = "rule"


def person_groups():
    """Group ids: 0 = MLB, then one per (level, age band). Returns (offsets, n_groups, sdmap)."""
    off, g, sdmap = {}, 1, [0]
    for slot, lv in enumerate(MINOR_LEVELS, start=1):
        off[lv] = g
        nb = len(AGE_EDGES[lv]) + 1
        g += nb
        sdmap += [slot] * nb
    return off, g, np.array(sdmap)


def group_of(level, age):
    off, _, _ = person_groups()
    level = np.asarray(level, dtype=object)
    age = np.asarray(age, float)
    out = np.zeros(len(level), int)
    for lv in MINOR_LEVELS:
        m = level == lv
        a = np.where(np.isnan(age[m]), DEFAULT_AGE[lv], age[m])
        out[m] = off[lv] + np.searchsorted(AGE_EDGES[lv], a, side="left")
    return out


def ages():
    """Season age (as of June 30) for every player-season key 'id_year'."""
    b, any_season = bios()
    bd = pd.concat([b, any_season]).drop_duplicates("player_id").set_index("player_id")["birth_date"]
    bd = pd.to_datetime(bd, errors="coerce")
    def f(keys):
        k = pd.Series(list(keys), dtype=str)
        pid = k.str.split("_").str[0].astype(int)
        yr = k.str.split("_").str[1].str[:4].astype(int)
        d = pid.map(bd)
        age = yr - d.dt.year - ((d.dt.month > 6) | ((d.dt.month == 6) & (d.dt.day > 30))).astype(float)
        return age.to_numpy(float)
    return f


# ---------------------------------------------------------------- data
def build_pa_minors() -> pd.DataFrame:
    cols = ["game_pk", "game_year", "level", "batter", "pitcher", "stand", "p_throws", "home_team",
            "away_team", "inning_topbot", "events", "on_1b", "on_2b", "on_3b", "outs_when_up",
            "fielder_2", "n_thruorder_pitcher", "woba_value", "at_bat_number", "game_date",
            "launch_speed_angle", "estimated_woba_using_speedangle", "bb_type"]
    p = pd.read_parquet(PROC / "pitches_minors.parquet", columns=cols)
    p = p[p["level"].isin(MINOR_LEVELS)]
    pa = p[p["events"].notna()].copy()
    aa = download_aa.load()          # Double-A: play-by-play, already one row per PA
    if "AA" in MINOR_LEVELS and len(aa):
        pa = pd.concat([pa, aa[[c for c in cols if c in aa]]], ignore_index=True)
    print("minor-league PAs by level:", pa["level"].value_counts().to_dict())
    pa["outcome"] = pa["events"].map(S.OUTCOME)
    pa = pa[pa["outcome"].notna()]
    pa["lsa"] = pa["launch_speed_angle"].astype(float)
    bbe = pa["outcome"].isin(["HR", "1B", "2B", "3B", "OUT"])
    xw = pa["estimated_woba_using_speedangle"].astype(float)
    pa["xwoba"] = np.where(bbe & xw.notna(), xw, pa["woba_value"].astype(float))

    pa_arch = pd.read_parquet(PROC / "pitcher_archetypes_minors.parquet")[["pitcher", "game_year", "archetype"]]
    b_arch = pd.read_parquet(PROC / "batter_archetypes_minors.parquet")[["batter", "game_year", "archetype", "bats"]]
    pa = pa.merge(pa_arch.rename(columns={"archetype": "p_arch"}), on=["pitcher", "game_year"], how="left")
    pa = pa.merge(b_arch.rename(columns={"archetype": "b_arch"}), on=["batter", "game_year"], how="left")
    pa = borrow_archetypes(pa)

    b, _ = bios()
    pos = b.set_index(["player_id", "season"])["position"]
    bpos = pos.reindex(pd.MultiIndex.from_arrays([pa["batter"], pa["game_year"]])).to_numpy()
    n0 = len(pa)
    pa = pa[(bpos != "P") & pa["p_arch"].notna() & pa["b_arch"].notna()]
    print(f"minor-league PAs kept {len(pa):,} of {n0:,} (dropped pitchers batting / unassigned)")
    # xwOBA needs exit velocity and launch angle. In 2022 only the Pacific Coast League
    # parks and Charlotte had batted-ball tracking: the other games have pitches but no EV/LA
    # and cannot be graded, so they are left out (as is any later game without tracking).
    # The wOBA key needs no tracking, so then every game counts, Double-A included.
    if not set(O.KEY_NAME.values()) <= NO_TRACKING_KEYS:
        bip = pa["outcome"].isin(["HR", "1B", "2B", "3B", "OUT"])
        tracked = pa.loc[bip].assign(t=pa.loc[bip, "lsa"].notna()).groupby("game_pk")["t"].mean()
        ok = pa["game_pk"].map(tracked).fillna(0) >= 0.5
        print(f"games without batted-ball tracking dropped: {(tracked < 0.5).sum():,} "
              f"({(~ok).sum():,} PAs; by season {pa.loc[~ok, 'game_year'].value_counts().sort_index().to_dict()})")
        pa = pa[ok]

    ump = pd.read_parquet(ROOT / "data" / "raw" / "umpires_minors.parquet")
    pa = pa.merge(ump, on="game_pk", how="left")
    pa = add_question_features(pa, level_col="level")   # park (per level, every season), temp, wind
    yr = pa["game_year"].astype(str)
    lv = pa["level"] + ":"
    top = pa["inning_topbot"] == "Top"
    pa["fld_team"] = lv + np.where(top, pa["home_team"], pa["away_team"]) + yr
    pa["bat_team"] = lv + np.where(top, pa["away_team"], pa["home_team"]) + yr
    pa["catcher"] = lv + pa["fielder_2"].astype("Int64").astype(str) + "_" + yr
    pa["ump"] = lv + pa["hp_umpire"].fillna(-1).astype(int).astype(str)
    pa["base_out"] = (pa["on_1b"].notna().astype(int).astype(str) + pa["on_2b"].notna().astype(int).astype(str)
                      + pa["on_3b"].notna().astype(int).astype(str) + pa["outs_when_up"].astype(int).astype(str))
    pa["tto"] = pa["n_thruorder_pitcher"].clip(upper=3).fillna(1).astype(int)
    pa["season"] = pa["game_year"]
    pa["lvl"] = pa["level"] + yr
    pa["h_item"] = pa["p_arch"] + "|" + pa["stand"]
    switch = pa["b_arch"].str.startswith("BS")
    pa["p_item"] = np.where(switch, pa["b_arch"], pa["b_arch"] + "|" + pa["p_throws"])
    return pa.reset_index(drop=True)


def borrow_archetypes(pa):
    """Untracked levels (Double-A): an opponent tracked in Triple-A or MLB that season keeps
    that archetype; anyone else gets the average question for his hand ('R?', 'B?')."""
    un = pa["level"].isin(UNTRACKED).to_numpy()
    if not un.any():
        return pa
    pa = pa.copy()
    for col, who, files in (("p_arch", "pitcher", ("pitcher_archetypes_minors", "pitcher_archetypes")),
                            ("b_arch", "batter", ("batter_archetypes_minors", "batter_archetypes"))):
        for f in files:
            if not (PROC / f"{f}.parquet").exists():
                continue
            t = pd.read_parquet(PROC / f"{f}.parquet")[[who, "game_year", "archetype"]].drop_duplicates([who, "game_year"])
            got = pa[[who, "game_year"]].merge(t, on=[who, "game_year"], how="left")["archetype"].to_numpy()
            fill = un & pa[col].isna().to_numpy()
            pa.loc[fill, col] = got[fill]
        miss = un & pa[col].isna().to_numpy()
        pa.loc[miss, col] = (pa.loc[miss, "p_throws"].astype(str) + "?") if col == "p_arch" else "B?"
        print(f"untracked levels, {col}: {(un & ~miss).sum():,} PAs with a borrowed archetype, "
              f"{miss.sum():,} with the average question")
    return pa


def load():
    mlb = pd.read_parquet(PROC / "pa.parquet")
    mlb["level"] = "MLB"
    mi = pd.read_parquet(PROC / "pa_minors.parquet")
    mi = mi[mi["level"].isin(MINOR_LEVELS)].reset_index(drop=True)
    fits = O.load_fits()
    return mlb, mi, fits


def main_level(mlb, mi, col):
    """Each player-season's main level (most PA / batters faced): MLB or AAA."""
    n = pd.concat([mlb[[col, "game_year", "level"]], mi[[col, "game_year", "level"]]])
    c = n.groupby([col, "game_year", "level"]).size().unstack(fill_value=0).reindex(columns=LEVELS, fill_value=0)
    lab = c.idxmax(axis=1)
    lab.index = [f"{a}_{b}" for a, b in lab.index]
    return lab, c


# ---------------------------------------------------------------- calibration
def lookup(labels, values, keys, default=0.0):
    s = pd.Series(values, index=pd.Index(labels).astype(str))
    return pd.Series(keys).astype(str).map(s).fillna(default).to_numpy()


def item_index(items, keys):
    """Question index; an (archetype, side) pair never asked in MLB falls back to the other side."""
    lab = pd.Index(items)
    ix = lab.get_indexer(keys)
    miss = ix < 0
    if miss.any():
        alt = [k[:-1] + ("L" if k.endswith("R") else "R") if "|" in k else k for k in np.asarray(keys)[miss]]
        ix[miss] = lab.get_indexer(alt)
    return ix


def question_difficulty(d, f, side):
    """MLB difficulty of each row's question; an opponent with no archetype (untracked level)
    gets the average question for his hand. Returns (difficulty, found)."""
    item_col = "h_item" if side == "hitter" else "p_item"
    ix = item_index(f["items"], d[item_col].to_numpy())
    diff = f["fit"].d[np.where(ix < 0, 0, ix)]
    miss = np.flatnonzero(ix < 0)
    gen = pd.Series([S.generic_label(i, side, t) for i, t in zip(d[item_col].to_numpy()[miss],
                                                                 d["p_throws"].to_numpy()[miss])], dtype=object)
    gen = gen.map(f.get("generic", {})).to_numpy(dtype=float)
    found = ix >= 0
    found[miss] = ~np.isnan(gen)
    diff[miss[~np.isnan(gen)]] = gen[~np.isnan(gen)]
    return diff, found


def fixed_offset(d, f, side, s, is_mlb, class_L, defense=None):
    """Everything calibrated on MLB: -difficulty + season + base-out + tto + temperature and
    wind (every row) + park, opposing team, catcher, umpire (MLB rows only) + pitchers' own
    MLB defense (MLB rows; `defense`: fielding team -> effect, from the hitters' model)."""
    fit, env = f["fit"], f["env"]
    diff, ok = question_difficulty(d, f, side)
    off = -diff
    cols = S.env_cols(O.key(side), s, side)
    cols.setdefault("humid", "humid")
    for b in env:
        e = lookup(env[b], fit.env[b], d[cols[b]])
        off = off + (e if b in SHARED_ENV else np.where(is_mlb, e, 0.0))
    if defense is not None:
        off = off + np.where(is_mlb, d["fld_team"].map(defense).fillna(0).to_numpy(), 0.0)
    if s == "within":  # start each ball at the MLB class average (Graded Contact layer 2)
        off = off + d["lsa"].map(CLASS_OF).map(class_L).fillna(0).to_numpy()
    return off, ok


def mlb_defense(fits, side, s):
    """Pitchers' defense sections: fielding team -> its effect in the hitters' model."""
    if side != "pitcher" or s not in O.key(side).defense_sections:
        return None
    h = fits["hitter"][s]
    return pd.Series(h["fit"].env["opp"], index=h["env"]["opp"])


def calibrate(mlb, mi, fits, side, s, holdout=frozenset(), verbose=True):
    """Calibration step for one section of one side. `holdout`: person keys whose MLB
    evidence is withheld (for the honest bridge test)."""
    person_col = "batter" if side == "hitter" else "pitcher"
    opp_col_id = "pitcher" if side == "hitter" else "batter"
    f = fits[side][s]
    a = float(f["fit"].a[0])  # Rasch: one slope, = MLB population sd in logits
    class_L = _class_logit(mlb)

    m_mi, y_mi = O.key(side).rows(mi, s)
    d_mi = mi[np.asarray(m_mi, bool)].copy()
    d_mi["y"] = np.asarray(y_mi, float)[np.asarray(m_mi, bool)]
    d_mi["pkey"] = d_mi[person_col].astype(str) + "_" + d_mi["game_year"].astype(str)
    d_mi["okey"] = d_mi[opp_col_id].astype(str) + "_" + d_mi["game_year"].astype(str)
    opps = set(d_mi["okey"])

    m_ml, y_ml = O.key(side).rows(mlb, s)
    m_ml = np.asarray(m_ml, bool)
    okey_ml = mlb[opp_col_id].astype(str) + "_" + mlb["game_year"].astype(str)
    take = m_ml & okey_ml.isin(opps).to_numpy()
    if holdout:  # held-out players' MLB plate appearances are not used at all
        pkey_ml = mlb[person_col].astype(str) + "_" + mlb["game_year"].astype(str)
        take &= ~pkey_ml.isin(list(holdout)).to_numpy()
    d_ml = mlb[take].copy()
    d_ml["y"] = np.asarray(y_ml, float)[take]
    d_ml["pkey"] = d_ml[person_col].astype(str) + "_" + d_ml["game_year"].astype(str)
    d_ml["okey"] = okey_ml[take]
    d = pd.concat([d_ml, d_mi], ignore_index=True)
    is_mlb = (d["level"] == "MLB").to_numpy()

    off, ok = fixed_offset(d, f, side, s, is_mlb, class_L, defense=mlb_defense(fits, side, s))
    # MLB rows: the test-taker is fixed at his MLB score (he is part of the calibrated test)
    th_mlb = pd.Series(f["fit"].theta * a, index=pd.Index(f["persons"]).astype(str))
    off = off + np.where(is_mlb, d["pkey"].map(th_mlb).fillna(0).to_numpy(), 0.0)
    d, off, is_mlb = d[ok].reset_index(drop=True), off[ok], is_mlb[ok]

    lab_p, _ = main_level(mlb, mi, person_col)
    lab_o, _ = main_level(mlb, mi, opp_col_id)
    g_of = {lv: i for i, lv in enumerate(LEVELS)}

    # test-takers: minor-league rows only (their MLB evidence enters as a pseudo-observation)
    persons = pd.Index(sorted(set(d.loc[~is_mlb, "pkey"])))
    pidx = np.where(is_mlb, -1, persons.get_indexer(d["pkey"]))
    main = persons.map(lab_p).fillna("AAA").to_numpy(dtype=object)
    # main minor-league level (for MLB-main players whose MLB evidence is held out)
    mi_main = (d.loc[~is_mlb].groupby("pkey")["level"].agg(lambda x: x.value_counts().idxmax())
               .reindex(persons).to_numpy(dtype=object))
    age = ages()(persons)
    # MLB likelihood only (prior removed, including an equated fit's links to other seasons)
    m_lik, p_lik = likelihood_part(f["fit"])
    idx = pd.Index(f["persons"]).astype(str).get_indexer(persons)
    t = np.where(idx >= 0, m_lik[np.where(idx < 0, 0, idx)], np.nan)
    mean_lik = np.nan_to_num(t)
    prec_lik = np.where(idx >= 0, p_lik[np.where(idx < 0, 0, idx)], 0.0)
    has = ~np.isnan(t) & ~persons.isin(list(holdout))
    target = np.where(has, a * mean_lik, 0.0)
    prec = np.where(has, prec_lik / a ** 2, 0.0)
    # MLB-main players with MLB evidence: the MLB population; everyone else: level x age
    mlb_main = (main == "MLB") & has
    pgroup = np.where(mlb_main, 0, group_of(np.where(main == "MLB", mi_main, main), age))
    _, n_pg, sdmap = person_groups()

    opps_ix = pd.Index(sorted(set(d["okey"])))
    oidx = opps_ix.get_indexer(d["okey"])
    ogroup = opps_ix.map(lab_o).map(g_of).fillna(1).astype(int).to_numpy()

    blocks = {
        "person": Block(pidx, len(persons), pgroup, sd=[a] * len(LEVELS), eb=[False] + [True] * len(MINOR_LEVELS),
                        sdmap=sdmap, mean_free=np.r_[False, np.ones(n_pg - 1, bool)], target=target, prec=prec),
        "opp": Block(oidx, len(opps_ix), ogroup, sd=[0.2] * len(LEVELS), eb=[True] * len(LEVELS),
                     mean_free=[False] + [True] * len(MINOR_LEVELS)),
    }
    labels = {"person": persons, "opp": opps_ix}
    opp_team = "fld_team" if side == "hitter" else "bat_team"
    extra = {"lvl": "lvl", "park": "park", "opp_team": opp_team}
    if mlb_defense(fits, side, s) is not None:   # pitchers: their own minor-league defense
        extra["def_team"] = "fld_team"
    if s in O.key(side).ump_sections:
        extra.update(catcher="catcher", ump="ump")
    for b, col in extra.items():
        u = pd.Index(sorted(set(d.loc[~is_mlb, col])))
        blocks[b] = Block(np.where(is_mlb, -1, u.get_indexer(d[col])), len(u), sd=[TAU_M[b]])
        labels[b] = u
    if verbose:
        print(f"[{side}] {s}: {len(d):,} rows ({(~is_mlb).sum():,} minors), {len(persons):,} players "
              f"({int((prec > 0).sum()):,} with MLB evidence), {len(opps_ix):,} opponents "
              f"({int((ogroup == 0).sum()):,} mainly MLB)", flush=True)
    fit = fit_bridge(d["y"].to_numpy(), off, blocks, family=O.key(side).family[s], verbose=verbose)
    # everything but the test-taker, per row: what the scoring step holds fixed
    rest = off.copy()
    for b, blk in blocks.items():
        if b != "person":
            m = blk.idx >= 0
            rest[m] += fit.effect[b][blk.idx[m]]
    return dict(fit=fit, labels=labels, a=a, rows=d[["pkey", "okey", "level", "y"]].assign(rest=rest, gpk=d["game_pk"].to_numpy()),
                is_mlb=is_mlb, mlb_mean=S.season_means(f))


# ---------------------------------------------------------------- scoring
def score_side(mi, cal, side, prior=OFFICIAL_PRIOR, sections=None):
    """One ability per player-season-LEVEL from that level's PAs only, everything else fixed
    at the calibrated values.
    prior: "rule" (official, as for MLB scores: complete tests no prior, incomplete tests
    the MLB population), "mlb" (MLB population for everyone), "level_age" (that level and
    age band's population, from calibration), "level", or "flat" (none for anyone)."""
    person_col = "batter" if side == "hitter" else "pitcher"
    pkey = mi[person_col].astype(str) + "_" + mi["game_year"].astype(str) + "|" + mi["level"]
    people = mi.groupby(pkey).agg(player_id=(person_col, "first"), season=("game_year", "first"),
                                  level=("level", "first"), pa=("outcome", "size"))
    people["age"] = ages()(people["player_id"].astype(str) + "_" + people["season"].astype(str))
    grp = group_of(people["level"], people["age"])
    for s in sections or O.key(side).sections:
        c = cal[side][s]
        fit, a = c["fit"], c["a"]
        r = c["rows"][~c["is_mlb"]]
        ix = people.index.get_indexer(r["pkey"] + "|" + r["level"])
        pm, psd = fit.mean["person"][grp], fit.sd["person"][grp]
        if prior == "level":  # level only: PA-weighted average of the level's age bands
            for lv in MINOR_LEVELS:
                m = (people["level"] == lv).to_numpy()
                if m.any():
                    w = np.bincount(grp[m], people["pa"].to_numpy()[m], len(fit.mean["person"]))
                    pm = np.where(m, np.sum(w * fit.mean["person"]) / w.sum(), pm)
        # the MLB average of that season (0 unless the MLB fit equates seasons)
        mlb_avg = a * people["season"].map(c.get("mlb_mean", {})).fillna(0.0).to_numpy(float)
        if prior == "flat":
            pm, psd = mlb_avg, np.full(len(people), S.NO_PULL_SD * a)
        elif prior == "mlb":
            pm, psd = mlb_avg, np.full(len(people), a)
        elif prior == "rule":
            pm = mlb_avg
            psd = np.where(people["pa"].to_numpy() >= S.COMPLETE, S.NO_PULL_SD * a, a)
        eff, se = score_persons(r["y"].to_numpy(), r["rest"].to_numpy(), ix, len(people), pm, psd, phi=fit.phi)
        people[f"th_{s}"] = eff / a
        people[f"se_{s}"] = se / a
    return people.reset_index(drop=True)


def calibrate_all(mlb, mi, fits, holdout=None, verbose=True):
    holdout = holdout or {}
    return {side: {s: calibrate(mlb, mi, fits, side, s, holdout=holdout.get(side, frozenset()), verbose=verbose)
                   for s in O.key(side).sections} for side in ("hitter", "pitcher")}


# ---------------------------------------------------------------- the official MLB scale
def finish(mlb, fits, people, side):
    """Composite on the MLB standard form, then the official MLB total and scale."""
    if side == "hitter":
        ba = pd.read_parquet(PROC / "batter_archetypes_minors.parquet")[["batter", "game_year", "bats", "archetype", "name"]]
        ba = ba.rename(columns={"batter": "player_id", "game_year": "season", "archetype": "batter_type"})
        people = people.merge(ba, on=["player_id", "season"], how="left")
    else:
        pa_ = pd.read_parquet(PROC / "pitcher_archetypes_minors.parquet")[["pitcher", "game_year", "p_throws", "archetype", "name"]]
        pa_ = pa_.rename(columns={"pitcher": "player_id", "game_year": "season", "archetype": "pitcher_type",
                                  "p_throws": "throws"})
        people = people.merge(pa_, on=["player_id", "season"], how="left")
    # untracked levels (Double-A): players with no archetype row get name and hands from bios
    b, any_season = bios()
    bio = pd.concat([b, any_season]).drop_duplicates(["player_id", "season"]).set_index(["player_id", "season"])
    any_bio = any_season.set_index("player_id")
    keys = pd.MultiIndex.from_arrays([people["player_id"], people["season"]])
    for col, src in (("name", "name"), ("bats", "bats"), ("throws", "throws")):
        if col in people:
            v = pd.Series(bio[src].reindex(keys).to_numpy(), index=people.index)
            v = v.fillna(people["player_id"].map(any_bio[src]))
            people[col] = people[col].fillna(v)
    if side == "hitter":
        people["bats"] = people["bats"].fillna("R")
    # the official rule, exactly as for MLB scores: dropped sections count as average, then
    # the learned total and the 0-1000 scale (official.py; spec built by no_pull.py)
    people = O.prepare(people, side)
    val, sem = S.composite(mlb, side, fits[side], people, O.key(side))
    people["value_std_form"] = val
    people = pd.concat([people, O.apply(people, sem, side)], axis=1)
    people["complete_test"] = people["pa"] >= S.COMPLETE
    # percentile among that season's complete MLB tests (what the 0-1000 scale means),
    # and among complete tests at his own level
    off = pd.read_csv(RES / f"{side}s_{MLB_OFFICIAL}.csv")
    mlb_c = off[off["pa"] >= S.COMPLETE]
    people["mlb_percentile"] = [round(100 * (mlb_c.loc[mlb_c["season"] == y, "score"] < sc).mean())
                                for y, sc in zip(people["season"], people["score"])]
    comp = people[people["complete_test"]]
    people["level_percentile"] = [
        round(100 * (comp.loc[(comp["season"] == y) & (comp["level"] == lv), "score"] < sc).mean())
        if ((comp["season"] == y) & (comp["level"] == lv)).any() else np.nan
        for y, lv, sc in zip(people["season"], people["level"], people["score"])]
    return people.sort_values(["season", "level", "score"], ascending=[True, True, False])


def level_summary(cal):
    rows = []
    for side in cal:
        for s, c in cal[side].items():
            f = c["fit"]
            off, _, _ = person_groups()
            for lv in MINOR_LEVELS:
                edges = AGE_EDGES[lv]
                for b in range(len(edges) + 1):
                    gi = off[lv] + b
                    band = (f"<={edges[0]}" if b == 0 else f"{edges[-1] + 1}+" if b == len(edges)
                            else f"{edges[b - 1] + 1}-{edges[b]}")
                    rows.append(dict(side=side, section=s, level=lv, age=band,
                                     player_mean=f.mean["person"][gi] / c["a"], player_sd=f.sd["person"][gi] / c["a"]))
            for i, lv in enumerate(LEVELS):
                rows.append(dict(side=side, section=s, level=lv, opp_mean=f.mean["opp"][i], opp_sd=f.sd["opp"][i]))
            for lab, e in zip(c["labels"]["lvl"], f.effect["lvl"]):
                rows.append(dict(side=side, section=s, level=lab, env=e))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-pa", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="reuse the saved calibration; only rescore")
    args = ap.parse_args()
    if args.rebuild_pa or not (PROC / "pa_minors.parquet").exists():
        build_pa_minors().to_parquet(PROC / "pa_minors.parquet", index=False)
    mlb, mi, fits = load()
    if args.rescore:
        cal = pd.read_pickle(PROC / f"bridge_{OUT_TAG}.pkl")
    else:
        cal = calibrate_all(mlb, mi, fits)
        pd.to_pickle(cal, PROC / f"bridge_{OUT_TAG}.pkl")
    level_summary(cal).to_csv(RES / f"levels_{OUT_TAG}.csv", index=False)
    for side in ("hitter", "pitcher"):
        ppl = finish(mlb, fits, score_side(mi, cal, side), side)
        ppl.to_csv(RES / f"{side}s_{OUT_TAG}.csv", index=False)
        top = ppl[ppl["complete_test"]].sort_values("score", ascending=False)
        print(side, ppl.groupby(["season", "level"])["score"].describe()[["count", "mean", "50%", "max"]].round(0))
        print(top[["name", "season", "level", "pa", "score", "score_sem", "mlb_percentile"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
