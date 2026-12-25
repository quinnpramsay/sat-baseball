"""The official scoring rule (v11), shared by MLB scores (no_pull.py builds it) and minor-league
scores (minors.py applies it, Triple-A and Double-A), so all go through identical code.

  * answer key, one number per plate appearance, one section, no levels: its wOBA value
    (answer_keys "woba"), from one fixed set of weights for every season and level, for
    hitters and pitchers alike (pitchers' own defense removed);
  * the question = opponent archetype + park + temperature + wind (weather.py);
  * seasons equated through returning players (score.EQUATE, irt.py), so a score means the
    same in any season; minor-league levels through bridge players (minors.py);
  * a complete test (score.COMPLETE = 100+ PA or batters faced) is scored from the player's
    own answers, with no pull toward the average; an incomplete test keeps the pull;
  * a section counts only if a player's own results can measure it (no_pull.section_test);
  * total = the expected wOBA per PA on the standard test in a neutral park and weather, on
    the 0-1000 scale (500 = average regular). With more than one kept section the weights
    are learned (as in v8).

The spec (sections kept, weights, scale) is results/official_v11_official.json.
v10 (xwOBA outcome for hitters, xFIP for pitchers): KEY_NAME = {"hitter": "xwoba", "pitcher": "xfip"}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from answer_keys import KEYS, TAG as KEY_TAG

KEY_NAME = {"hitter": "woba", "pitcher": "woba"}   # the answer key of each test
RES = Path(__file__).resolve().parents[1] / "results"
PROC = RES.parent / "data" / "processed"
TAG = "v11_official"


def key(side):
    return KEYS[KEY_NAME[side]]


def base(side):
    """The MLB fit of a test's key: score.py --key woba (both tests in one run)."""
    return KEY_TAG[KEY_NAME[side]]


def load_fits():
    """{side: that test's fits}, each from its own key's pickle (fits_v11_woba)."""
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
