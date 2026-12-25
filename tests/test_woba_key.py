"""The wOBA answer key: one fixed set of weights, measured from the data."""
import numpy as np
import pandas as pd
import pytest

import answer_keys as A


def pa_table():
    ev = ["walk", "hit_by_pitch", "single", "double", "triple", "home_run",
          "strikeout", "field_out", "field_error", "walk", "single"]
    wv = [0.70, 0.72, 0.88, 1.25, 1.60, 2.05, 0.0, 0.0, 0.0, 0.68, 0.90]
    return pd.DataFrame({"events": ev, "woba_value": wv})


def test_weights_are_the_mean_value_of_each_event():
    w = A.measure_woba_weights(pa_table())
    assert w == {"BB": 0.69, "HBP": 0.72, "1B": 0.89, "2B": 1.25, "3B": 1.6, "HR": 2.05}


def test_outs_strikeouts_and_errors_score_zero():
    w = A.measure_woba_weights(pa_table())
    ans = A.woba_answer(pa_table(), w)
    assert ans.tolist()[6:9] == [0.0, 0.0, 0.0]
    assert ans.iloc[5] == pytest.approx(2.05)


def test_same_event_same_answer_in_any_season_and_level():
    w = A.measure_woba_weights(pa_table())
    t = pd.DataFrame({"events": ["double", "double", "double"], "game_year": [2021, 2026, 2024],
                      "level": ["MLB", "AA", "AAA"]})
    assert A.woba_answer(t, w).nunique() == 1


def test_key_rows_are_fractions_and_value_undoes_them(tmp_path, monkeypatch):
    f = tmp_path / "woba_weights.json"
    monkeypatch.setattr(A, "WOBA_WEIGHTS", f)
    f.write_text(pd.Series(A.measure_woba_weights(pa_table())).to_json())
    key = A.KEYS["woba"]
    m, y = key.rows(pa_table(), "woba")
    assert m.all() and (y >= 0).all() and (y <= 1).all() and y.max() == 1
    value = key.make_value(pa_table())
    assert np.allclose(value({"woba": y.to_numpy()}), A.woba_answer(pa_table()))
    assert key.defense_sections == {"woba"} and A.TAG["woba"] == "v11_woba"
