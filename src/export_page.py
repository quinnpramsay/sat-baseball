"""Export compact JSON for the score-report page (results/page/)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "page"
from answer_keys import KEYS, TAG

OFFICIAL = "graded"  # Graded Contact
SECTIONS = KEYS[OFFICIAL].sections
SCORES = "v7_graded_weighted"  # Graded Contact sections, optimally weighted total (section_weights.py)


def main(tag=SCORES):
    OUT.mkdir(exist_ok=True)
    rows = []
    for side in ("hitter", "pitcher"):
        df = pd.read_csv(RES / f"{side}s_{tag}.csv")
        type_col = "batter_type" if side == "hitter" else "pitcher_type"
        for r in df.itertuples(index=False):
            d = r._asdict()
            rows.append([
                side[0], d["name"] if isinstance(d["name"], str) else f"#{d['player_id']}",
                int(d["season"]), int(d["pa"]), int(d["score"]), int(d["score_sem"]),
                int(d["percentile"]), d.get(type_col) if isinstance(d.get(type_col), str) else "",
                *[int(d[f"{s}_score"]) for s in SECTIONS],
                *[int(round(d[f"{s}_sem"])) for s in SECTIONS],
            ])
    with open(OUT / "players.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")
    print(len(rows), "rows", (OUT / "players.json").stat().st_size // 1024, "KB")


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
    out = {}
    for side in ("hitter", "pitcher"):
        info = json.loads((RES / f"{side}_scale_{tag}.json").read_text())
        out[side[0]] = {"pts_sd": round(info["points_per_sd"]),
                        "pts_010": round(info["points_per_001_value"] * 10)}
    wts = json.loads((RES / f"section_weights_{tag}.json").read_text())
    out["weights"] = {side[0]: wts[side]["weights_share"] for side in ("hitter", "pitcher")}
    with open(OUT / "scale.json", "w") as f:
        json.dump(out, f)
    print("scale", out)


if __name__ == "__main__":
    main()
    archetype_text()
    scale()
