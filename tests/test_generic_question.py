"""Double-A opponents with no archetype get the average question for their hand."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
import minors as M     # noqa: E402
import score as S      # noqa: E402


class Fit:
    def __init__(self, d):
        self.d = np.asarray(d, float)


def test_generic_labels():
    assert S.generic_label("R07|L", "hitter", "R") == "R?|L"
    assert S.generic_label("BS02", "pitcher", "L") == "B?|L"
    assert S.generic_label("B11|R", "pitcher", "R") == "B?|R"


def test_average_question_is_the_mean_of_questions_asked_with_those_hands():
    items = ["L01|R", "R01|L", "R02|L"]                  # sorted, as score.codes makes them
    d = pd.DataFrame({"h_item": ["R01|L", "R01|L", "R02|L", "L01|R"], "p_throws": ["R", "R", "R", "L"]})
    g = S.generic_difficulty(d, Fit([0.5, 1.0, 4.0]), "hitter")
    assert g == {"R?|L": pytest.approx(2.0), "L?|R": pytest.approx(0.5)}


def test_question_difficulty_uses_the_average_question_when_the_archetype_is_unknown():
    f = {"items": ["L01|R", "R01|L", "R02|L"], "fit": Fit([0.5, 1.0, 4.0]),
         "generic": {"R?|L": 2.0, "L?|R": 0.5}}
    rows = pd.DataFrame({"h_item": ["R02|L", "R?|L", "L?|R", "L?|L"], "p_throws": ["R", "R", "L", "L"]})
    diff, ok = M.question_difficulty(rows, f, "hitter")
    assert diff[:3].tolist() == [4.0, 2.0, 0.5]
    assert ok.tolist() == [True, True, True, False]     # no average question for that hand pair
