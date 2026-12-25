"""The level link with no age: bridge players alone put Double-A and Triple-A on the MLB scale.

Simulated hitters' test, built the way minors.calibrate builds it: MLB rows have the hitter
fixed at his (known) MLB ability; minor-league hitters get one ability per season, the same at
every level they play; each opponent has his own difficulty; each minor level has its own
environment. Hitters' true level averages: MLB 0, Triple-A -0.5, Double-A -1.0 logits. Some
hitters play two levels in the same season (bridge players). No age anywhere."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from irt_bridge import Block, fit_bridge   # noqa: E402

TRUE_MEAN = {"MLB": 0.0, "AAA": -0.5, "AA": -1.0}       # hitters
OPP_MEAN = {"MLB": 0.0, "AAA": -0.4, "AA": -0.8}         # pitchers (lower = easier)
ENV = {"AAA": 0.1, "AA": 0.2}
LEVELS = ["MLB", "AAA", "AA"]


def simulate(seed=0, per_level=600, n_bridge=(250, 250, 150), n_opp=300, per=80):
    rng = np.random.default_rng(seed)
    hit_level, hit_theta = [], []
    for lv in LEVELS:
        hit_level += [lv] * per_level
        hit_theta += list(rng.normal(TRUE_MEAN[lv], 0.5, per_level))
    hit_level, hit_theta = np.array(hit_level), np.array(hit_theta)
    # bridge players: a second level in the same season (MLB<->AAA, AAA<->AA, MLB<->AA)
    second = np.full(len(hit_level), None, dtype=object)
    idx = {lv: np.flatnonzero(hit_level == lv) for lv in LEVELS}
    for (a, b), k in zip((("MLB", "AAA"), ("AAA", "AA"), ("MLB", "AA")), n_bridge):
        second[rng.choice(idx[a][second[idx[a]] == None], k, replace=False)] = b  # noqa: E711
    opp_level = np.repeat(LEVELS, n_opp)
    opp_diff = np.array([rng.normal(OPP_MEAN[lv], 0.3) for lv in opp_level])
    rows = []
    for h in range(len(hit_level)):
        for lv in [hit_level[h]] + ([second[h]] if second[h] else []):
            o = rng.choice(np.flatnonzero(opp_level == lv), per)
            rows.append((np.full(per, h), np.full(per, LEVELS.index(lv)), o))
    h, lvl, o = (np.concatenate(x) for x in zip(*rows))
    env = np.array([0.0, ENV["AAA"], ENV["AA"]])[lvl]
    eta = hit_theta[h] - opp_diff[o] + env
    y = (rng.random(len(eta)) < 1 / (1 + np.exp(-eta))).astype(float)
    return y, h, lvl, o, hit_level, hit_theta, opp_level, opp_diff


def calibrate(y, h, lvl, o, hit_level, hit_theta, opp_level, opp_diff):
    is_mlb = lvl == 0
    # MLB rows: hitter fixed at his MLB ability, MLB opponents' difficulty known (calibrated on MLB)
    off = np.where(is_mlb, hit_theta[h] - opp_diff[o], 0.0)
    persons = np.unique(h[~is_mlb])
    pidx = np.where(is_mlb, -1, np.searchsorted(persons, h))
    main = hit_level[persons]
    group = np.array([LEVELS.index(m) for m in main])
    has_mlb = main == "MLB"                                  # MLB evidence as a pseudo-observation
    target = np.where(has_mlb, hit_theta[persons], 0.0)
    prec = np.where(has_mlb, 400.0, 0.0)
    minor_opps = np.unique(o[~is_mlb])
    oidx = np.where(is_mlb, -1, np.searchsorted(minor_opps, o))
    ogroup = np.array([LEVELS.index(lv) for lv in opp_level[minor_opps]])
    blocks = {
        "person": Block(pidx, len(persons), group, sd=[0.5] * 3, eb=[False, True, True],
                        mean_free=[False, True, True], target=target, prec=prec),
        "opp": Block(oidx, len(minor_opps), ogroup, sd=[0.3] * 3, eb=[True] * 3, mean_free=[False, True, True]),
        "lvl": Block(np.where(is_mlb, -1, lvl - 1), 2, sd=[1.0]),
    }
    return fit_bridge(y, off, blocks, verbose=False)


def test_bridge_players_recover_each_levels_hitters():
    fit = calibrate(*simulate())
    m = fit.mean["person"]
    assert m[0] == 0
    assert m[1] == pytest.approx(TRUE_MEAN["AAA"], abs=0.12)
    assert m[2] == pytest.approx(TRUE_MEAN["AA"], abs=0.15)


def test_level_difficulty_is_recovered():
    """What a minor-league row adds besides the hitter: level environment plus the level's
    opponent effect (minus their difficulty); the two are only identified together."""
    fit = calibrate(*simulate(seed=1))
    for i, lv in ((1, "AAA"), (2, "AA")):
        est = fit.effect["lvl"][i - 1] + fit.mean["opp"][i]
        assert est == pytest.approx(ENV[lv] - OPP_MEAN[lv], abs=0.15)
