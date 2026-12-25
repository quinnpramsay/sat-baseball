"""The four answer keys: how each plate appearance is graded.

  true      v1. What actually happened: K? -> BB/HBP? -> HR? -> hit on BIP? -> XBH on hit?
  contact   Contact quality. K and BB as v1; batted balls graded by Statcast's
            contact class: barrel? -> solid? -> flare/burner? -> else weak/topped/under.
            Each class is worth its league-average actual wOBA.
  expected  Expected outcomes. K and BB as v1; each batted ball graded by its
            xwOBA (EV + launch angle, sprint speed on some grounders) instead of the result.
  graded    GRADED CONTACT (the official key). Contact grade (barrel / solid / flare tree)
            PLUS xwOBA within the grade:
            the same answer key for hitters and pitchers; each test learns how much of
            the within-class detail is skill.
  re24      Run value. One section: the change in run expectancy over the 24
            base-out states plus runs scored, summed over the PA.
  xwoba     xwOBA OUTCOME (v9-v10). One section: each PA's xwOBA (strikeout 0,
            walk / HBP its wOBA value, batted ball Statcast's xwOBA). One question, one
            answer, no levels.
  woba      wOBA (v11, official for hitters AND pitchers). One section: each PA's actual
            wOBA value from ONE fixed set of linear weights, the same in every season and at
            every level. Needs no pitch or batted-ball tracking, so Double-A can be graded.

Every key returns, per section, which PAs answer it and the answer (0/1, a
fraction, or runs), and a `value` function that turns section predictions into
the composite (expected wOBA, or runs per PA for re24) for one question.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

XW_MAX = 2.1  # largest xwOBA on a batted ball; answers are xwOBA / XW_MAX
BBE = ["HR", "1B", "2B", "3B", "OUT"]


@dataclass
class Key:
    name: str
    sections: list
    sign: dict                      # +1 if more of the event is good for the HITTER
    family: dict                    # section -> "logit" | "quasi" | "gauss"
    ump_sections: set               # get catcher + umpire controls
    defense_sections: set           # pitchers: remove own team's defense (from hitters' model)
    rows: Callable                  # (pa, section) -> (mask, y)
    make_value: Callable            # pa -> value(P) function
    label: str = ""
    section_labels: dict = field(default_factory=dict)
    offset: Callable = None         # (pa, section) -> per-row fixed offset, or None
    raw_eta: set = field(default_factory=set)  # sections whose value() needs the linear predictor


# ---------- true outcomes (v1) ----------
def _true_rows(pa, s):
    o = pa["outcome"]
    if s == "contact":
        return np.ones(len(pa), bool), o.eq("K")
    if s == "eye":
        return o.ne("K"), o.eq("BB")
    if s == "power":
        return ~o.isin(["K", "BB"]), o.eq("HR")
    if s == "hitting":
        return o.isin(["1B", "2B", "3B", "OUT"]), o.isin(["1B", "2B", "3B"])
    return o.isin(["1B", "2B", "3B"]), o.isin(["2B", "3B"])


def _true_value(pa):
    w = pa.groupby("outcome")["woba_value"].mean()
    n = pa["outcome"].value_counts()
    w_xbh = (w["2B"] * n["2B"] + w["3B"] * n["3B"]) / (n["2B"] + n["3B"])

    def value(P):
        k = P["contact"]
        bb = (1 - k) * P["eye"]
        bat = (1 - k) * (1 - P["eye"])
        hr = bat * P["power"]
        hit = bat * (1 - P["power"]) * P["hitting"]
        xbh = hit * P["gap"]
        return bb * w["BB"] + hr * w["HR"] + xbh * w_xbh + (hit - xbh) * w["1B"]
    return value


# ---------- contact quality ----------
def _bbe_tracked(pa):
    return pa["outcome"].isin(BBE) & pa["lsa"].notna()


def _contact_rows(pa, s):
    if s in ("contact", "eye"):
        return _true_rows(pa, s)
    b, c = _bbe_tracked(pa), pa["lsa"]
    if s == "barrel":
        return b, c.eq(6)
    if s == "solid":
        return b & c.ne(6), c.eq(5)
    return b & c.lt(5), c.eq(4)  # flare / burner vs weak, topped, under


def _contact_value(pa):
    w_bb = pa.loc[pa["outcome"].eq("BB"), "woba_value"].mean()
    b = pa[_bbe_tracked(pa)]
    wc = b.groupby(b["lsa"].clip(upper=6).where(b["lsa"] >= 4, 3))["woba_value"].mean()  # 3 = weak/topped/under

    def value(P):
        k = P["contact"]
        bb = (1 - k) * P["eye"]
        bbe = (1 - k) * (1 - P["eye"])
        pb, ps, pf = P["barrel"], P["solid"], P["flare"]
        on_contact = pb * wc[6] + (1 - pb) * (ps * wc[5] + (1 - ps) * (pf * wc[4] + (1 - pf) * wc[3]))
        return bb * w_bb + bbe * on_contact
    return value


# ---------- expected outcomes ----------
def _expected_rows(pa, s):
    if s in ("contact", "eye"):
        return _true_rows(pa, s)
    m = pa["outcome"].isin(BBE)
    return m, (pa["xwoba"].clip(0, XW_MAX) / XW_MAX)


def _expected_value(pa):
    w_bb = pa.loc[pa["outcome"].eq("BB"), "woba_value"].mean()

    def value(P):
        k = P["contact"]
        bb = (1 - k) * P["eye"]
        bbe = (1 - k) * (1 - P["eye"])
        return bb * w_bb + bbe * XW_MAX * P["xbbe"]
    return value


# ---------- graded contact (official): contact grade + xwOBA within the grade ----------
CLASS_OF = {6: 6, 5: 5, 4: 4, 3: 3, 2: 3, 1: 3}  # 3 = weak / topped / under


def _class_xw(pa):
    """League mean xwOBA by contact class (the 'expected' value of each class)."""
    b = pa[_bbe_tracked(pa)]
    return b.groupby(b["lsa"].map(CLASS_OF))["xwoba"].mean()


def _class_logit(pa):
    m = (_class_xw(pa) / XW_MAX).clip(1e-4, 1 - 1e-4)
    return np.log(m / (1 - m))


def _graded_rows(pa, s):
    if s != "within":
        return _contact_rows(pa, s)
    return _bbe_tracked(pa), (pa["xwoba"].clip(0, XW_MAX) / XW_MAX)


def _graded_offset(pa, s):
    """Within-class section: start each ball at its class average, so theta measures
    quality BEYOND the contact class (no double counting with barrel/solid/flare)."""
    if s != "within":
        return None
    return pa["lsa"].map(CLASS_OF).map(_class_logit(pa)).fillna(0).to_numpy()


def _graded_value(pa):
    w_bb = pa.loc[pa["outcome"].eq("BB"), "woba_value"].mean()
    L = _class_logit(pa)

    def value(P):  # P["within"] is the linear predictor (see raw_eta)
        k = P["contact"]
        bb = (1 - k) * P["eye"]
        bbe = (1 - k) * (1 - P["eye"])
        X = {c: XW_MAX / (1 + np.exp(-(L[c] + P["within"]))) for c in (3, 4, 5, 6)}
        pb, ps, pf = P["barrel"], P["solid"], P["flare"]
        on_contact = pb * X[6] + (1 - pb) * (ps * X[5] + (1 - ps) * (pf * X[4] + (1 - pf) * X[3]))
        return bb * w_bb + bbe * on_contact
    return value


# ---------- RE24 ----------
def _re24_rows(pa, s):
    return np.ones(len(pa), bool), pa["re24"]


def _re24_value(pa):
    return lambda P: P["re24"]


# ---------- xwOBA outcome (v9, official): ONE section, each PA's xwOBA ----------
def _xwoba_rows(pa, s):
    """Every PA answers one question: how good was its xwOBA? Strikeout ~0, walk / HBP its
    wOBA value, ball in play Statcast's xwOBA (EV + launch angle). Batted balls with no
    tracking cannot be graded and are left out."""
    m = ~(pa["outcome"].isin(BBE) & pa["lsa"].isna())
    return m, (pa["xwoba"].clip(0, XW_MAX) / XW_MAX)


def _xwoba_value(pa):
    return lambda P: XW_MAX * P["xwoba"]


# ---------- xFIP (v10, official for PITCHERS): ONE section, each PA's xFIP weight ----------
# xFIP = (13 * FB * lgHR/FB + 3 * (BB + HBP) - 2 * K) / IP + constant. Per plate appearance:
# strikeout -2, walk / HBP +3, fly ball 13 * lgHR/FB (expected home runs, whatever happened),
# any other ball in play 0. Fly balls = Statcast fly balls + popups + any home run (FanGraphs
# counts infield flies and essentially every homer as fly balls). lgHR/FB = MLB, by season
# (data/processed/pa.parquet), also used for Triple-A so a fly ball is worth the same at every
# level. Answers enter the model as (weight + 2) / 5, in [0, 1].
LG_HR_FB = {2021: 0.1485, 2022: 0.1265, 2023: 0.1411, 2024: 0.1296, 2025: 0.1326, 2026: 0.1297}
XFIP_LO, XFIP_SPAN = -2.0, 5.0
BF_PER_IP = 4.196        # MLB plate appearances per half-inning in pa.parquet (graded PAs)
C_FIP = 3.15             # FanGraphs FIP constant, ~2021-2025 average (puts xFIP on the ERA scale)


def xfip_weight(pa):
    fb = pa["bb_type"].isin(["fly_ball", "popup"]) | (pa["outcome"] == "HR")
    hrfb = pa["game_year"].map(LG_HR_FB).astype(float)
    return np.select([pa["outcome"] == "K", pa["outcome"] == "BB", fb],
                     [-2.0, 3.0, 13.0 * hrfb], 0.0)


def _xfip_rows(pa, s):
    m = ~(pa["outcome"].isin(BBE) & pa["bb_type"].isna())
    return m, pd.Series((xfip_weight(pa) - XFIP_LO) / XFIP_SPAN, index=pa.index)


def _xfip_value(pa):
    """Expected xFIP weight per batter faced (x BF_PER_IP + C_FIP = xFIP on the ERA scale)."""
    return lambda P: XFIP_LO + XFIP_SPAN * P["xfip"]


# ---------- wOBA (v11, official): ONE section, each PA's wOBA value from fixed weights ----------
# The SAT grades every form with the same answer key: a right answer is worth the same in any
# year. Here that means one set of linear weights for every season and level. The weights are
# measured, not typed in: score.build_pa takes the mean of Statcast's woba_value for each event
# over all MLB seasons pooled and writes them to data/processed/woba_weights.json; every level
# (Triple-A, Double-A) reads that file. Outs, strikeouts and reached-on-error are 0, as in wOBA.
# Run environment differences between years (ball, rules) are left to the season control.
WOBA_EVENT = {"walk": "BB", "hit_by_pitch": "HBP", "single": "1B", "double": "2B",
              "triple": "3B", "home_run": "HR"}
WOBA_WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "processed" / "woba_weights.json"


def measure_woba_weights(pa):
    """{event class: mean woba_value} over the given (MLB) plate appearances."""
    cls = pa["events"].map(WOBA_EVENT)
    w = pa.loc[cls.notna(), "woba_value"].astype(float).groupby(cls[cls.notna()]).mean()
    return {k: round(float(v), 4) for k, v in w.items()}


def woba_weights():
    return json.loads(WOBA_WEIGHTS.read_text())


def woba_answer(pa, weights=None):
    """Each PA's wOBA value from the fixed weights (0 for outs, strikeouts and errors)."""
    w = weights or woba_weights()
    return pa["events"].map(WOBA_EVENT).map(w).fillna(0.0).astype(float)


def _woba_rows(pa, s):
    w = woba_weights()
    return np.ones(len(pa), bool), woba_answer(pa, w) / max(w.values())


def _woba_value(pa):
    top = max(woba_weights().values())
    return lambda P: top * P["woba"]


KEYS = {
    "true": Key("true", ["contact", "eye", "power", "hitting", "gap"],
                {"contact": -1, "eye": 1, "power": 1, "hitting": 1, "gap": 1},
                dict.fromkeys(["contact", "eye", "power", "hitting", "gap"], "logit"),
                {"contact", "eye"}, {"hitting", "gap"}, _true_rows, _true_value,
                "True outcomes"),
    "contact": Key("contact", ["contact", "eye", "barrel", "solid", "flare"],
                   {"contact": -1, "eye": 1, "barrel": 1, "solid": 1, "flare": 1},
                   dict.fromkeys(["contact", "eye", "barrel", "solid", "flare"], "logit"),
                   {"contact", "eye"}, set(), _contact_rows, _contact_value,
                   "Contact quality"),
    "expected": Key("expected", ["contact", "eye", "xbbe"],
                    {"contact": -1, "eye": 1, "xbbe": 1},
                    {"contact": "logit", "eye": "logit", "xbbe": "quasi"},
                    {"contact", "eye"}, set(), _expected_rows, _expected_value,
                    "Expected outcomes (xwOBA)"),
    "graded": Key("graded", ["contact", "eye", "barrel", "solid", "flare", "within"],
                 {"contact": -1, "eye": 1, "barrel": 1, "solid": 1, "flare": 1, "within": 1},
                 {"contact": "logit", "eye": "logit", "barrel": "logit", "solid": "logit",
                  "flare": "logit", "within": "quasi"},
                 {"contact", "eye"}, set(), _graded_rows, _graded_value,
                 "Graded Contact", offset=_graded_offset, raw_eta={"within"}),
    "xfip": Key("xfip", ["xfip"], {"xfip": 1}, {"xfip": "quasi"},
                {"xfip"}, set(), _xfip_rows, _xfip_value, "xFIP"),
    "xwoba": Key("xwoba", ["xwoba"], {"xwoba": 1}, {"xwoba": "quasi"},
                 {"xwoba"}, set(), _xwoba_rows, _xwoba_value, "xwOBA outcome"),
    # pitchers: their own team's defense is removed (from the hitters' model), as for "true"
    "woba": Key("woba", ["woba"], {"woba": 1}, {"woba": "quasi"},
                {"woba"}, {"woba"}, _woba_rows, _woba_value, "wOBA"),
    "re24": Key("re24", ["re24"], {"re24": 1}, {"re24": "gauss"},
                {"re24"}, {"re24"}, _re24_rows, _re24_value, "RE24 run value"),
}
TAG = {"true": "v1_true_outcomes", "contact": "v2_contact_quality",
       "expected": "v3_expected_outcomes", "re24": "v4_re24", "graded": "v5_graded_contact",
       "xwoba": "v9_xwoba", "xfip": "v10_xfip", "woba": "v11_woba"}
