"""Double-A play-by-play -> plate appearances with Statcast column names.

The feed below is a small hand-built example in the MLB Stats API's game-feed layout (only the
fields download_aa reads); the players and plays are made up to exercise the parser."""
import numpy as np

import download_aa as D


def play(i, inning, half, batter, pitcher, event, outs, post=(None, None, None), complete=True):
    m = {"batter": {"id": batter}, "pitcher": {"id": pitcher},
         "batSide": {"code": "L"}, "pitchHand": {"code": "R"}}
    for k, pid in zip(("postOnFirst", "postOnSecond", "postOnThird"), post):
        if pid:
            m[k] = {"id": pid}
    return {"about": {"atBatIndex": i, "inning": inning, "halfInning": half, "isComplete": complete},
            "matchup": m, "result": {"type": "atBat", "eventType": event}, "count": {"outs": outs}}


def feed():
    plays = [
        play(0, 1, "top", 101, 900, "single", 0, post=(101, None, None)),
        play(1, 1, "top", 102, 900, "walk", 0, post=(102, 101, None)),
        play(2, 1, "top", 103, 900, "strikeout", 1, post=(102, 101, None)),
        play(3, 1, "top", 104, 900, "grounded_into_double_play", 3),
        play(4, 1, "bottom", 201, 800, "home_run", 0),
    ]
    plays += [play(5 + k, 2, "top", 105 + k, 900, "field_out", min(k + 1, 3)) for k in range(6)]
    plays.append(play(11, 3, "top", 111, 900, "single", 0, complete=False))
    box = {"teams": {
        "home": {"battingOrder": [201, 202], "players": {"ID201": {"position": {"abbreviation": "SS"}},
                                                         "ID202": {"position": {"abbreviation": "C"}}}},
        "away": {"battingOrder": [101, 102], "players": {"ID101": {"position": {"abbreviation": "C"}},
                                                         "ID102": {"position": {"abbreviation": "1B"}}}}}}
    return {"gameData": {"game": {"pk": 555}, "datetime": {"officialDate": "2025-06-10"},
                         "teams": {"home": {"abbreviation": "HOM"}, "away": {"abbreviation": "AWY"}}},
            "liveData": {"plays": {"allPlays": plays}, "boxscore": box}}


def test_one_row_per_completed_plate_appearance():
    d = D.parse_feed(feed())
    assert len(d) == 11                       # the incomplete play is left out
    assert (d["level"] == "AA").all() and (d["game_year"] == 2025).all()
    assert d["at_bat_number"].tolist()[:2] == [1, 2]


def test_runners_and_outs_are_the_state_before_the_plate_appearance():
    d = D.parse_feed(feed())
    r = d.set_index("at_bat_number")
    assert r.loc[1, ["on_1b", "on_2b", "outs_when_up"]].isna().tolist()[:2] == [True, True]
    assert r.loc[2, "on_1b"] == 101 and r.loc[2, "outs_when_up"] == 0
    assert r.loc[3, "on_1b"] == 102 and r.loc[3, "on_2b"] == 101
    assert r.loc[4, "outs_when_up"] == 1
    assert np.isnan(r.loc[5, "on_1b"]) and r.loc[5, "outs_when_up"] == 0   # new half-inning


def test_sides_catcher_and_times_through_the_order():
    d = D.parse_feed(feed()).set_index("at_bat_number")
    assert d.loc[1, "inning_topbot"] == "Top" and d.loc[5, "inning_topbot"] == "Bot"
    assert d.loc[1, "fielder_2"] == 202        # home team fields in the top half
    assert d.loc[5, "fielder_2"] == 101
    tto = d.loc[d["pitcher"] == 900, "n_thruorder_pitcher"].tolist()
    assert tto == [1] * 9 + [2]                # 10th batter faced starts the second time through


def test_tracking_columns_are_empty():
    d = D.parse_feed(feed())
    for c in D.EMPTY:
        assert d[c].isna().all()
