"""Plain-English labels for pitcher archetypes (results/archetypes_readable.csv)."""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
NAMES = {"FF": "4-seam", "SI": "sinker", "FC": "cutter", "SL": "slider/sweeper", "CU": "curve", "OFF": "change/split"}


def slot(a):
    return ("submarine" if a < 10 else "sidearm" if a < 25 else "low 3/4" if a < 35
            else "3/4" if a < 45 else "high 3/4" if a < 55 else "over-the-top")


def label(r):
    mix = sorted(((r[f"use_{g}"], g) for g in NAMES), reverse=True)
    main = ", ".join(f"{NAMES[g]} {u:.0%}" for u, g in mix if u >= 0.08)
    ft, inch = divmod(round(r["height_in"]), 12)
    brk = ""
    if r["use_SL"] + r["use_CU"] >= 0.15:
        brk = (f"; breaker {r['br_gap']:.0f} mph slower, {abs(r['br_hb']):.0f}\" sweep, "
               f"{r['br_ivb']:+.0f}\" IVB")
    return (f"{r.name[0]}HP {ft}'{inch}\", {slot(r['arm_angle'])} ({r['arm_angle']:.0f} deg), "
            f"{r['extension']:.1f} ft ext | FB {r['fb_velo']:.1f} mph, {r['fb_spin']:.0f} rpm, "
            f"{r['fb_ivb']:.0f}\" IVB, {r['fb_hb']:.0f}\" run | mix: {main}{brk}")


if __name__ == "__main__":
    a = pd.read_csv(RES / "archetypes.csv", index_col=0)
    out = pd.DataFrame({"pitcher_seasons": a["pitcher_seasons"], "description": a.apply(label, axis=1),
                        "examples_latest": a["examples_latest"]})
    out.to_csv(RES / "archetypes_readable.csv")
    for k, r in out.iterrows():
        print(f"{k} ({r.pitcher_seasons}): {r.description}\n      e.g. {r.examples_latest}")
