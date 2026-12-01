"""Ensemble: average of the contact-quality and expected-outcomes scores (same 50/50 for
hitters and pitchers), put back on the 0-1000 scale. Also builds its odd/even halves
so reliability can be compared. Writes {side}s_v6_ensemble.csv and halves_v6_ensemble.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
PARTS = ["v2_contact_quality", "v3_expected_outcomes"]
OUT = "v6_ensemble"
REGULAR, COMPLETE, EDGE = 300, 100, 25


def main():
    for side in ("hitter", "pitcher"):
        zs, sems, base = [], [], None
        for tag in PARTS:
            df = pd.read_csv(RES / f"{side}s_{tag}.csv").set_index(["player_id", "season"])
            pts = json.loads((RES / f"{side}_scale_{tag}.json").read_text())["points_per_sd"]
            zs.append((df["score"] - 500) / pts)
            sems.append(df["score_sem"] / pts)
            base = df[["name", "pa"]] if base is None else base
        avg = sum(zs) / len(zs)
        sem = sum(sems) / len(sems)  # the two keys' errors are highly correlated: no averaging gain
        reg = base["pa"] >= REGULAR
        z = (avg - avg[reg].mean()) / avg[reg].std()
        pts = (500 - EDGE) / z.abs().max()
        out = base.copy()
        out["score"] = (500 + pts * z).round()
        out["score_sem"] = (pts * sem / avg[reg].std()).round()
        out["complete_test"] = out["pa"] >= COMPLETE
        out = out.reset_index()
        comp = out[out["complete_test"]]
        out["percentile"] = [round(100 * (comp.loc[comp["season"] == y, "score"] < s).mean())
                             for y, s in zip(out["season"], out["score"])]
        out.to_csv(RES / f"{side}s_{OUT}.csv", index=False)
        (RES / f"{side}_scale_{OUT}.json").write_text(json.dumps({"points_per_sd": round(pts, 2)}))

    halves = []
    parts = [pd.read_csv(RES / f"halves_{t}.csv") for t in PARTS]
    for side in ("hitter", "pitcher"):
        h = [p[p["side"] == side].set_index(["player_id", "season"]) for p in parts]
        out = h[0][["pa_a", "pa_b"]].copy()
        for half in ("a", "b"):
            zz = []
            for p in h:
                ok = p[f"pa_{half}"] >= 150
                s = p[f"score_{half}"]
                zz.append((s - s[ok].mean()) / s[ok].std())
            out[f"score_{half}"] = sum(zz) / len(zz)
        halves.append(out.assign(side=side).reset_index())
    pd.concat(halves).to_csv(RES / f"halves_{OUT}.csv", index=False)
    print("ensemble written")


if __name__ == "__main__":
    main()
