"""Phase 6: does the test work?

1. Reliability  refit on odd-numbered vs even-numbered games; r between halves,
                stepped up to full length (Spearman-Brown). The SAT is ~0.9.
2. Stability    r(score in year t, score in year t+1) vs the same for raw stats.
3. Prediction   does score in year t predict ACTUAL wOBA in year t+1 better than
                raw wOBA in year t does? (pitchers: also a FIP-style rate)
4. Fairness     correlation with the home park's run environment. A fair test
                should not care where you play (raw stats do).

Usage: python src/validate.py --key true|contact|expected|re24
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import score as S
from answer_keys import KEYS, TAG

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MIN = 300  # PA / BF in both seasons


def raw_stats(pa: pd.DataFrame, side: str) -> pd.DataFrame:
    col = "batter" if side == "hitter" else "pitcher"
    g = pa.groupby([col, "game_year"])
    o = pa["outcome"]
    t = pd.DataFrame({
        "n": g.size(),
        "woba": g["woba_value"].mean(),
        "fip_rate": (pa.assign(f=13 * o.eq("HR") + 3 * o.eq("BB") - 2 * o.eq("K"))
                     .groupby([col, "game_year"])["f"].mean()),
        # where they played their home games (most common home park as the home side)
        "home_park": (pa[(pa["inning_topbot"] == ("Bot" if side == "hitter" else "Top"))]
                      .groupby([col, "game_year"])["park"].agg(lambda s: s.mode().iat[0])),
    }).reset_index().rename(columns={col: "player_id", "game_year": "season"})
    return t


def split_half(pa, tag, key):
    """Refit on odd and on even games; save every player's two half scores."""
    out = {}
    for half in (0, 1):
        sub = pa[(pa["game_pk"] % 2) == half].reset_index(drop=True)
        # single-season fits: links to a player's other seasons would raise the split-half r
        hit, pit = S.fit_all(sub, key, equate=False)
        for side, fits in (("hitter", hit), ("pitcher", pit)):
            ppl, _ = S.score_side(sub, side, fits, key)
            out[(side, half)] = ppl.set_index(["player_id", "season"])
    rows, halves = [], []
    cols = (["pa", "score", "value_std_form"] + [f"{s}_score" for s in key.sections]
            + [f"th_{s}" for s in key.sections] + [f"se_{s}" for s in key.sections])
    for side in ("hitter", "pitcher"):
        a, b = out[(side, 0)][cols], out[(side, 1)][cols]
        j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
        halves.append(j.assign(side=side).reset_index())
        j = j[(j["pa_a"] >= MIN / 2) & (j["pa_b"] >= MIN / 2)]
        for c in ["score"] + [f"{s}_score" for s in key.sections]:
            r = j[f"{c}_a"].corr(j[f"{c}_b"])
            rows.append(dict(side=side, measure=c, n=len(j), half_r=r, full_reliability=2 * r / (1 + r)))
    pd.concat(halves).to_csv(RES / f"halves_{tag}.csv", index=False)
    return pd.DataFrame(rows)


def raw_split_half(pa):
    """Same odd/even-game reliability for plain season wOBA (no model)."""
    rows = []
    for side, col in (("hitter", "batter"), ("pitcher", "pitcher")):
        g = pa.assign(half=pa["game_pk"] % 2).groupby([col, "game_year", "half"])["woba_value"]
        t = pd.DataFrame({"n": g.size(), "woba": g.mean()}).unstack("half")
        t = t[(t[("n", 0)] >= MIN / 2) & (t[("n", 1)] >= MIN / 2)]
        r = t[("woba", 0)].corr(t[("woba", 1)])
        rows.append(dict(side=side, measure="raw wOBA", n=len(t), half_r=r, full_reliability=2 * r / (1 + r)))
    return pd.DataFrame(rows)


def year_to_year(ppl, raw, side):
    d = ppl.merge(raw, on=["player_id", "season"])
    nxt = d[["player_id", "season", "score", "woba", "fip_rate", "n"]].copy()
    nxt["season"] -= 1
    j = d.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))
    j = j[(j["n"] >= MIN) & (j["n_next"] >= MIN)]
    rows = [
        dict(side=side, test="stability", measure="score", r=j["score"].corr(j["score_next"])),
        dict(side=side, test="stability", measure="raw wOBA", r=j["woba"].corr(j["woba_next"])),
        dict(side=side, test="predict next wOBA", measure="score", r=j["score"].corr(j["woba_next"])),
        dict(side=side, test="predict next wOBA", measure="raw wOBA", r=j["woba"].corr(j["woba_next"])),
    ]
    if side == "pitcher":
        rows.append(dict(side=side, test="predict next wOBA", measure="FIP-style rate",
                         r=j["fip_rate"].corr(j["woba_next"])))
    sign = 1 if side == "hitter" else -1  # pitchers: high score = LOW wOBA allowed
    for r in rows:
        if r["measure"] == "score" and r["test"] == "predict next wOBA":
            r["r"] *= sign
    for r in rows:
        r["n"] = len(j)
    return rows


def fairness(ppl, raw, pa, side):
    # park run environment = mean wOBA in that park-season (both teams)
    park_env = pa.groupby("park")["woba_value"].mean()
    d = ppl.merge(raw, on=["player_id", "season"])
    d = d[d["n"] >= MIN].copy()
    d["park_env"] = d["home_park"].map(park_env)
    sign = 1 if side == "hitter" else -1
    return [
        dict(side=side, test="r with home-park run environment", measure="score",
             r=sign * d["score"].corr(d["park_env"]), n=len(d)),
        dict(side=side, test="r with home-park run environment", measure="raw wOBA",
             r=d["woba"].corr(d["park_env"]), n=len(d)),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="graded", choices=list(KEYS))
    ap.add_argument("--skip-split", action="store_true")
    args = ap.parse_args()
    key = KEYS[args.key]
    args.tag = TAG[args.key]
    pa = pd.read_parquet(S.PROC / "pa.parquet")
    rows = []
    for side in ("hitter", "pitcher"):
        ppl = pd.read_csv(RES / f"{side}s_{args.tag}.csv")
        raw = raw_stats(pa, side)
        rows += year_to_year(ppl, raw, side)
        rows += fairness(ppl, raw, pa, side)
    res = pd.DataFrame(rows)
    res.to_csv(RES / f"validation_{args.tag}.csv", index=False)
    print(res.round(3).to_string(index=False))
    if not args.skip_split:
        rel = pd.concat([split_half(pa, args.tag, key), raw_split_half(pa)], ignore_index=True)
        rel.to_csv(RES / f"reliability_{args.tag}.csv", index=False)
        print(rel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
