"""The official scoring rule (v10), shared by MLB scores (no_pull.py builds it) and Triple-A
scores (minors.py applies it), so both go through identical code.

  * answer key, one number per plate appearance, one section, no levels:
      hitters   the xwOBA outcome (answer_keys "xwoba"): how good the PA's xwOBA was;
      pitchers  xFIP (answer_keys "xfip"): the PA's xFIP weight (K -2, BB/HBP +3,
                fly ball 13 x league HR/FB, other balls in play 0);
  * a complete test (score.COMPLETE = 100+ PA or batters faced) is scored from the player's
    own answers, with no pull toward the average; an incomplete test keeps the pull;
  * a section counts only if a player's own results can measure it (no_pull.section_test);
  * total = the expected answer per PA on the standard test (xwOBA for hitters, xFIP weight
    per batter faced for pitchers), on the 0-1000 scale (500 = average regular). With more
    than one kept section the weights are learned (as in v8).

The spec (sections kept, weights, scale) is results/official_v10_official.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from answer_keys import KEYS, TAG as KEY_TAG

KEY_NAME = {"hitter": "xwoba", "pitcher": "xfip"}   # the answer key of each test
RES = Path(__file__).resolve().parents[1] / "results"
PROC = RES.parent / "data" / "processed"
TAG = "v10_official"


def key(side):
    return KEYS[KEY_NAME[side]]


def base(side):
    """The MLB fit of a test's key: score.py --key xwoba / --key xfip --side pitcher."""
    return KEY_TAG[KEY_NAME[side]]


def load_fits():
    """{side: that test's fits}, each from its own key's pickle (fits_v9_xwoba, fits_v10_xfip)."""
    return {side: pd.read_pickle(PROC / f"fits_{base(side)}.pkl")[side] for side in KEY_NAME}


def spec():
    return json.loads((RES / f"official_{TAG}.json").read_text())


def dropped(side, sp=None):
    sp = sp or spec()
    return [s for s in key(side).sections if s not in sp[side]["sections"]]


def prepare(people, side, sp=None):
    """Dropped sections count as league average (theta 0, no uncertainty) for everyone."""
    out = people.copy()
    for s in dropped(side, sp):
        out[f"th_{s}"] = 0.0
        out[f"se_{s}"] = 0.0
    return out


def apply(people, sem_value, side, sp=None):
    """0-1000 total, its SEM, and the kept sections' scores. `people` must be prepare()d and
    carry value_std_form (score.composite on the prepared abilities)."""
    sp = (sp or spec())[side]
    good = 1 if side == "hitter" else -1
    kept = sp["sections"]
    feat = list(sp["coef"])                       # value_std_form (+ kept abilities, if weighted)
    w = np.array([sp["coef"][c] for c in feat])
    th_feat = [c[3:] for c in feat[1:]]
    pts, mu, sd = sp["points_per_sd"], sp["mean_regular_total"], sp["sd_regular_total"]
    t = people[feat].to_numpy() @ w
    out = pd.DataFrame(index=people.index)
    out["score"] = (500 + pts * (t - mu) / sd).clip(0, 1000).round()
    var = (w[0] * np.asarray(sem_value)) ** 2
    if th_feat:
        var = var + ((people[[f"se_{s}" for s in th_feat]].to_numpy() * w[1:]) ** 2).sum(1)
    out["score_sem"] = (pts * np.sqrt(var) / sd).round()
    K = key(side)
    for s in K.sections:
        if s in kept:
            m, v = sp["section_mean"][s], sp["section_sd"][s]
            out[f"{s}_score"] = (500 + pts * K.sign[s] * good * (people[f"th_{s}"] - m) / v).clip(0, 1000).round()
            out[f"{s}_sem"] = (pts * people[f"se_{s}"] / v).round()
        else:
            out[f"{s}_score"] = np.nan
            out[f"{s}_sem"] = np.nan
    return out
