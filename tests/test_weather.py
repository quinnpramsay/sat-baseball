"""Park and weather as question features."""
import numpy as np
import pandas as pd
import pytest

import weather as W


@pytest.mark.parametrize("text, mph", [
    ("12 mph, Out To CF", 12.0), ("10 mph, Out To LF", 7.0), ("10 mph, In From CF", -10.0),
    ("10 mph, In From RF", -7.0), ("8 mph, L To R", 0.0), ("0 mph, None", 0.0), ("Calm", 0.0),
    ("5 mph, Varies", 0.0)])
def test_parse_wind(text, mph):
    assert W.parse_wind(text) == pytest.approx(mph)


@pytest.mark.parametrize("text", [None, "", "windy", "12 mph, Sideways"])
def test_unreadable_wind_is_nan(text):
    assert np.isnan(W.parse_wind(text))


def weather_table():
    return pd.DataFrame({"game_pk": [1, 2, 3, 4], "venue_id": [15, 15, None, 3],
                         "condition": ["Sunny", "Roof Closed", "Cloudy", None],
                         "temp": [91, 72, None, 49],
                         "wind": ["12 mph, Out To CF", "3 mph, Out To CF", "6 mph, In From CF", None]})


def test_features_bins_indoor_and_unknown():
    g = W.features(weather_table()).set_index("game_pk")
    assert g.loc[1, ["temp", "wind"]].tolist() == ["90+", "out 10+"]
    assert g.loc[2, ["temp", "wind"]].tolist() == ["indoor", "indoor"]     # roof closed
    assert g.loc[3, ["temp", "wind"]].tolist() == ["unknown", "in 5-9"]
    assert g.loc[4, ["temp", "wind"]].tolist() == ["<50", "unknown"]
    assert "humid" not in g


def test_humidity_is_used_only_when_present():
    w = weather_table().assign(humidity=[30, 85, np.nan, 50])
    g = W.features(w).set_index("game_pk")
    assert g["humid"].tolist() == ["<40", "indoor", "unknown", "40s-50s"]


def test_park_is_the_venue_in_that_season():
    pa = pd.DataFrame({"game_pk": [1, 2, 3, 9], "home_team": ["NYY", "NYY", "BOS", "SEA"],
                       "level": ["MLB", "MLB", "AAA", "AA"], "game_year": [2024, 2025, 2024, 2024]})
    out = W.add_question_features(pa, level_col="level", weather=weather_table())
    # one park factor per season: the same venue in 2024 and 2025 is two parks
    assert out["park"].tolist() == ["MLB:15_2024", "MLB:15_2025", "AAA:team:BOS_2024", "AA:team:SEA_2024"]
    assert out.loc[3, "temp"] == "unknown"


def test_no_weather_file_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "OUT", tmp_path / "missing.parquet")
    pa = pd.DataFrame({"game_pk": [1, 2], "home_team": ["NYY", "BOS"], "game_year": [2023, 2023]})
    out = W.add_question_features(pa)
    assert out["park"].tolist() == ["team:NYY_2023", "team:BOS_2023"]
    assert set(out["temp"]) == {"unknown"} and set(out["wind"]) == {"unknown"}
