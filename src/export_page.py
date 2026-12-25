"""Export compact JSON for the website (web/data/, not committed: run ./serve)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "web" / "data"
from answer_keys import KEYS, TAG

import official as O
OFFICIAL = O.KEY_NAME  # the answer keys: wOBA from fixed weights (hitters and pitchers)
SCORES = O.TAG  # official: wOBA, park and weather in the question, seasons equated, no pull (no_pull.py)
STAT = {"woba": "wOBA", "xwoba": "xwOBA", "xfip": "xFIP"}   # what the total is, per answer key


def iv(x):
    """int, or None for a section that is not part of the side's test (dropped: mostly luck)."""
    return None if pd.isna(x) else int(round(x))


def kept(side):
    return json.loads((RES / f"official_{SCORES}.json").read_text())[side]["sections"]


TEAM_NAMES = {
    "ATH": "Athletics", "OAK": "Athletics", "AZ": "Diamondbacks", "ATL": "Braves", "BAL": "Orioles",
    "BOS": "Red Sox", "CHC": "Cubs", "CIN": "Reds", "CLE": "Guardians", "COL": "Rockies", "CWS": "White Sox",
    "DET": "Tigers", "HOU": "Astros", "KC": "Royals", "LAA": "Angels", "LAD": "Dodgers", "MIA": "Marlins",
    "MIL": "Brewers", "MIN": "Twins", "NYM": "Mets", "NYY": "Yankees", "PHI": "Phillies", "PIT": "Pirates",
    "SD": "Padres", "SEA": "Mariners", "SF": "Giants", "STL": "Cardinals", "TB": "Rays", "TEX": "Rangers",
    "TOR": "Blue Jays", "WSH": "Nationals",
}


def team_pa():
    """PA (hitters) / batters faced (pitchers) by player, season and team. Pitchers' batters
    faced are split by role: SP = in games he started (faced his team's first batter; openers
    count as starters), RP = in relief. A swingman counts in both cohorts."""
    pa = pd.read_parquet(ROOT / "data" / "processed" / "pa.parquet",
                         columns=["game_pk", "at_bat_number", "batter", "pitcher", "game_year", "bat_team", "fld_team"])
    first = pa.loc[pa.groupby(["game_pk", "fld_team"])["at_bat_number"].idxmin(), ["game_pk", "fld_team", "pitcher"]]
    started = pd.MultiIndex.from_frame(first)
    pa["role"] = np.where(pd.MultiIndex.from_frame(pa[["game_pk", "fld_team", "pitcher"]]).isin(started), "SP", "RP")
    out = {}
    for side, col, tcol in (("hitter", "batter", "bat_team"), ("pitcher", "pitcher", "fld_team")):
        keys = [col, "game_year", "team"] + (["role"] if side == "pitcher" else [])
        t = pa.assign(team=pa[tcol].str[:-4]).groupby(keys).size().rename("n").reset_index()
        out[side] = t.rename(columns={col: "player_id", "game_year": "season"})
    return out


def pctl(x):
    """Percent of the other teams this team is ahead of (0-100)."""
    return ((x.rank(method="average") - 1) / max(len(x) - 1, 1) * 100).round().astype(int)


def wmean(m, keys, cols):
    """Playing-time-weighted mean of each column within groups."""
    w = m[cols].mul(m["n"], axis=0).assign(n=m["n"], **{k: m[k] for k in keys}).groupby(keys).sum()
    out = w[cols].div(w["n"], axis=0)
    out["n"] = w["n"]
    return out


def teams(tag, tp):
    """Hitting grade = PA-weighted mean of the team's hitters (PA with THAT team).
    Pitching grade = average of the rotation grade and the bullpen grade, each weighted by
    batters faced within its own cohort, so a staff isn't graded on how its innings split."""
    seasons = {}
    for side in ("hitter", "pitcher"):
        df = pd.read_csv(RES / f"{side}s_{tag}.csv")
        secs = kept(side)
        cols = ["score"] + [f"{s}_score" for s in secs]
        m = tp[side].merge(df[["player_id", "season", "name"] + cols], on=["player_id", "season"])
        cohorts = {}
        if side == "hitter":
            agg = wmean(m, ["season", "team"], cols)
        else:
            by_role = wmean(m, ["season", "team", "role"], cols)
            for role in ("SP", "RP"):
                c = by_role.xs(role, level="role")
                c = c.assign(pct=c.groupby(level="season")["score"].transform(pctl))
                cohorts[role] = c
            agg = (cohorts["SP"][cols] + cohorts["RP"][cols]) / 2
            agg["n"] = cohorts["SP"]["n"] + cohorts["RP"]["n"]
        for c in cols:
            agg[c + "_pct"] = agg.groupby(level="season")[c].transform(pctl)
        # most-used players with this team (a pitcher's role = where most of his batters faced came)
        pl = m.assign(sp=np.where(m.get("role", "") == "SP", m["n"], 0)).groupby(
            ["season", "team", "player_id"]).agg(name=("name", "first"), n=("n", "sum"), score=("score", "first"),
                                                  sp=("sp", "sum")).reset_index()
        pl["role"] = np.where(pl["sp"] * 2 >= pl["n"], "SP", "RP")
        top = (pl.sort_values("n", ascending=False).groupby(["season", "team"])
               .apply(lambda x: [[r.name if isinstance(r.name, str) else "", int(r.n), int(r.score)]
                                 + ([r.role] if side == "pitcher" else []) for r in x.head(12).itertuples()],
                      include_groups=False))
        for (season, team), r in agg.iterrows():
            t = seasons.setdefault(str(season), {}).setdefault(team, {"name": TEAM_NAMES.get(team, team)})
            t[side[0]] = {"score": round(r["score"], 1), "pct": int(r["score_pct"]), "n": int(r["n"]),
                          "sec": {s: [round(r[f"{s}_score"], 1), int(r[f"{s}_score_pct"])] for s in secs},
                          "top": top.loc[(season, team)]}
            for role, key in (("SP", "rot"), ("RP", "pen")):
                if role in cohorts:
                    c = cohorts[role].loc[(season, team)]
                    t[side[0]][key] = {"score": round(c["score"], 1), "pct": int(c["pct"]), "n": int(c["n"])}
    for season, ts in seasons.items():
        ov = pd.Series({k: (v["h"]["score"] + v["p"]["score"]) / 2 for k, v in ts.items() if "h" in v and "p" in v})
        op = pctl(ov)
        for k in ov.index:
            ts[k]["overall"] = {"score": round(ov[k], 1), "pct": int(op[k]),
                                "rank": int(ov.rank(ascending=False, method="min")[k])}
    with open(OUT / "teams.json", "w") as f:
        json.dump(seasons, f, ensure_ascii=False, separators=(",", ":"))
    print(sum(len(v) for v in seasons.values()), "team-seasons", (OUT / "teams.json").stat().st_size // 1024, "KB")


MINORS = "minors_v11"  # Triple-A and Double-A scores on the MLB scale (minors.py)


def season_age(ids, seasons):
    """Age as of June 30 of the season, from MLB and minor-league bios."""
    from prepare_minors import bios
    b, any_season = bios()
    bd = pd.to_datetime(pd.concat([b, any_season]).drop_duplicates("player_id").set_index("player_id")["birth_date"],
                        errors="coerce")
    d = pd.Series(ids).map(bd)
    late = ((d.dt.month > 6) | ((d.dt.month == 6) & (d.dt.day > 30))).astype(float)
    return (pd.Series(seasons) - d.dt.year - late).to_numpy()


def minors_rows():
    """Minor-league player-season-levels: same row layout; team = MLB parent organization(s),
    plus the minor-league club(s); percentile = among that season's complete MLB tests."""
    if not (RES / f"hitters_{MINORS}.csv").exists():
        return []
    mi = pd.read_parquet(ROOT / "data" / "processed" / "pa_minors.parquet",
                         columns=["batter", "pitcher", "game_year", "level", "bat_team", "fld_team"])
    aff = pd.read_parquet(ROOT / "data" / "raw" / "affiliates.parquet")
    aff = aff.drop_duplicates(["season", "level", "abbrev"]).set_index(["season", "level", "abbrev"])["parent"]
    rows = []
    for side, col, tcol in (("hitter", "batter", "bat_team"), ("pitcher", "pitcher", "fld_team")):
        club = mi[tcol].str.split(":").str[1].str[:-4]
        t = (mi.assign(club=club).groupby([col, "game_year", "level", "club"]).size().rename("n").reset_index()
             .sort_values("n", ascending=False))
        t["org"] = [aff.get((y, lv, c), "") for y, lv, c in zip(t["game_year"], t["level"], t["club"])]
        g = t.groupby([col, "game_year", "level"])
        clubs = (t["club"] + "|" + t["org"].fillna("")).groupby([t[col], t["game_year"], t["level"]]).agg(",".join)
        orgs = g["org"].agg(lambda x: ",".join(dict.fromkeys(o for o in x if o)))
        df = pd.read_csv(RES / f"{side}s_{MINORS}.csv")
        k = pd.MultiIndex.from_frame(df[["player_id", "season", "level"]])
        df["clubs"], df["orgs"] = clubs.reindex(k).to_numpy(), orgs.reindex(k).to_numpy()
        if "age" not in df:
            df["age"] = season_age(df["player_id"], df["season"])
        type_col = "batter_type" if side == "hitter" else "pitcher_type"
        for d in df.to_dict("records"):
            rows.append([
                side[0], d["name"] if isinstance(d["name"], str) else f"#{d['player_id']}",
                int(d["season"]), int(d["pa"]), int(d["score"]), int(d["score_sem"]),
                int(d["mlb_percentile"]), d.get(type_col) if isinstance(d.get(type_col), str) else "",
                *[iv(d[f"{s}_score"]) for s in O.key(side).sections],
                *[iv(d[f"{s}_sem"]) for s in O.key(side).sections],
                d["orgs"] if isinstance(d["orgs"], str) else "",
                d["level"], d["clubs"] if isinstance(d["clubs"], str) else "",
                int(d["age"]) if pd.notna(d["age"]) else None, int(d["player_id"]),
            ])
    return rows


def main(tag=SCORES):
    OUT.mkdir(parents=True, exist_ok=True)
    tp = team_pa()
    rows = []
    for side in ("hitter", "pitcher"):
        df = pd.read_csv(RES / f"{side}s_{tag}.csv")
        # every team a player played for that season, most playing time first
        tm = (tp[side].groupby(["player_id", "season", "team"])["n"].sum().reset_index()
              .sort_values("n", ascending=False).groupby(["player_id", "season"])["team"]
              .agg(",".join))
        df = df.join(tm, on=["player_id", "season"])
        df["age"] = season_age(df["player_id"], df["season"])
        type_col = "batter_type" if side == "hitter" else "pitcher_type"
        for r in df.itertuples(index=False):
            d = r._asdict()
            rows.append([
                side[0], d["name"] if isinstance(d["name"], str) else f"#{d['player_id']}",
                int(d["season"]), int(d["pa"]), int(d["score"]), int(d["score_sem"]),
                int(d["percentile"]), d.get(type_col) if isinstance(d.get(type_col), str) else "",
                *[iv(d[f"{s}_score"]) for s in O.key(side).sections],
                *[iv(d[f"{s}_sem"]) for s in O.key(side).sections],
                d["team"] if isinstance(d.get("team"), str) else "",
                "MLB", "", int(d["age"]) if pd.notna(d["age"]) else None, int(d["player_id"]),
            ])
    rows += minors_rows()
    with open(OUT / "players.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")
    print(len(rows), "rows", (OUT / "players.json").stat().st_size // 1024, "KB")
    teams(tag, tp)


def archetype_text():
    p = pd.read_csv(RES / "archetypes_readable.csv", index_col=0)
    b = pd.read_csv(RES / "batter_archetypes.csv", index_col=0)
    out = {k: r["description"] for k, r in p.iterrows()}
    side = {"R": "RHB", "L": "LHB", "S": "Switch"}
    for k, r in b.iterrows():
        ft, inch = divmod(round(r["height_in"]), 12)
        out[k] = (f"{side[k[1]]} {ft}'{inch}\" | chase {r['chase']:.0%}, zone swing {r['zswing']:.0%}, "
                  f"whiff {r['whiff']:.0%} | EV {r['ev_avg']:.1f}, EV90 {r['ev90']:.1f} mph | "
                  f"launch {r['la_avg']:.0f} deg, GB {r['gb_rate']:.0%}, pull {r['pull_rate']:.0%}")
    with open(OUT / "archetypes.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    print(len(out), "archetypes")


def validation(tag="v1_true_outcomes"):
    v = pd.read_csv(RES / f"validation_{tag}.csv")
    rows = []
    names = {"stability": "Same player, next season (r)",
             "predict next wOBA": "Predicts next season's actual wOBA (r)",
             "r with home-park run environment": "Tracks home-park run level (r)"}
    for side in ("hitter", "pitcher"):
        for test, label in names.items():
            sub = v[(v["side"] == side) & (v["test"] == test)].set_index("measure")["r"]
            rows.append(dict(test=label, group=side.title() + "s", score=round(float(sub["score"]), 3),
                             raw=round(float(sub["raw wOBA"]), 3), lower_is_better=test.startswith("r with")))
    rel = RES / f"reliability_{tag}.csv"
    if rel.exists():
        r = pd.read_csv(rel)
        for side in ("hitter", "pitcher"):
            x = r[(r["side"] == side) & (r["measure"] == "score")].iloc[0]
            w = r[(r["side"] == side) & (r["measure"] == "raw wOBA")]
            rows.insert(0 if side == "hitter" else 4, dict(
                test="Odd vs even games, full-season reliability", group=side.title() + "s",
                score=round(float(x["full_reliability"]), 3),
                raw=round(float(w["full_reliability"].iloc[0]), 3) if len(w) else None,
                lower_is_better=False))
    with open(OUT / "validation.json", "w") as f:
        json.dump(rows, f, indent=1)
    print(len(rows), "validation rows")


def scale(tag=SCORES):
    """Scale facts quoted on the page (points per SD, points per .010 of wOBA)."""
    from sklearn.linear_model import LinearRegression
    spec = json.loads((RES / f"official_{tag}.json").read_text())
    import answer_keys as A
    out = {"weights": {}, "sections": {}, "conv": {}}
    for side in ("hitter", "pitcher"):
        sp = spec[side]
        # the total is the expected answer per PA: points per .010 of it = points per sd * .010 / regulars' sd
        out[side[0]] = {"pts_sd": round(sp["points_per_sd"]),
                        "pts_010": round(sp["points_per_sd"] * 0.010 / sp["sd_regular_total"])}
        if list(sp["coef"]) == ["value_std_form"]:
            # score -> the expected answer: value = coef * (mu + (score - 500) * sd / pts)
            c, mu, sd, pts = sp["coef"]["value_std_form"], sp["mean_regular_total"], sp["sd_regular_total"], sp["points_per_sd"]
            a, b = c * (mu - 500 * sd / pts), c * sd / pts
            if O.KEY_NAME[side] == "xfip":   # xFIP weight per batter faced -> xFIP on the ERA scale
                a, b = a * A.BF_PER_IP + A.C_FIP, b * A.BF_PER_IP
                out[side[0]]["pts_xfip_010"] = round(0.10 / abs(b))
            out["conv"][side[0]] = {"stat": STAT.get(O.KEY_NAME[side], O.KEY_NAME[side]), "a": a, "b": b}
        # effective share of each kept section in the total (per sd of section score, regulars)
        df = pd.read_csv(RES / f"{side}s_{tag}.csv")
        r = df[df["pa"] >= 300]
        eff = np.abs(LinearRegression().fit(r[[f"{s}_score" for s in sp["sections"]]], r["score"]).coef_)
        out["weights"][side[0]] = dict(zip(sp["sections"], np.round(eff / eff.sum(), 3).tolist()))
        out["sections"][side[0]] = sp["sections"]
    with open(OUT / "scale.json", "w") as f:
        json.dump(out, f)
    print("scale", out)


if __name__ == "__main__":
    main()
    archetype_text()
    scale()
