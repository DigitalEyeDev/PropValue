"""Tests for src/predict.py, using the real saved model.  Run:  python -m pytest"""
import pytest

from src.predict import (MAX_BHK, MAX_SQFT, format_inr, known_area_types, known_locations,
                         load_model, predict_price, rare_locations)

VALID = {"location": "Whitefield", "area_type": "Super built-up Area", "total_sqft": 1200, "bhk": 2, "bath": 2}


def predict(**changes):
    return predict_price(**{**VALID, **changes})


def test_model_loads_once():
    assert load_model() is load_model()  # cached: the same object, not re-read from disk


def test_valid_input_gives_sensible_prediction():
    result = predict()
    assert 10 < result["price_lakhs"] < 500
    assert result["price_rupees"] == pytest.approx(result["price_lakhs"] * 100_000)
    assert result["price_per_sqft"] == pytest.approx(result["price_rupees"] / 1200)
    assert result["warnings"] == []  # Whitefield is a well-known location


def test_prediction_is_repeatable():
    # The forest averages its trees in parallel, and floating-point sums can differ in the
    # last digits depending on thread order (~1e-13 lakh). Equal to far less than a rupee is enough.
    assert predict()["price_lakhs"] == pytest.approx(predict()["price_lakhs"], rel=1e-9)


def test_location_matching_ignores_case_and_spaces():
    assert predict(location="  whitefield ")["input"]["location"] == "Whitefield"


def test_rare_location_gets_a_warning():
    rare = sorted(rare_locations())[0]
    result = predict(location=rare, total_sqft=1500, bhk=3)
    assert result["price_lakhs"] > 0
    assert "less reliable" in result["warnings"][0]


def test_dropdown_lists():
    assert "Whitefield" in known_locations()
    assert known_area_types() == ["Built-up Area", "Carpet Area", "Plot Area", "Super built-up Area"]


@pytest.mark.parametrize("changes, message", [
    ({"location": "Atlantis"}, "Unknown location"),
    ({"location": None}, "Unknown location"),
    ({"area_type": "Penthouse"}, "Area type"),
    ({"total_sqft": -500}, "positive"),
    ({"total_sqft": 0}, "positive"),
    ({"total_sqft": "1200"}, "positive"),          # text, not a number
    ({"total_sqft": MAX_SQFT + 1}, "at most"),
    ({"total_sqft": 500, "bhk": 3}, "too small"),   # < 300 sqft per bedroom
    ({"bhk": 0}, "BHK"),
    ({"bhk": 2.5}, "BHK"),
    ({"bhk": MAX_BHK + 1, "total_sqft": 5000}, "BHK"),
    ({"bath": 0}, "Bathrooms"),
    ({"bath": 5}, "more bathrooms"),                # 2 BHK allows at most 4
    ({"bath": True}, "Bathrooms"),                  # booleans are not numbers here
    ({"total_sqft": float("nan")}, "positive"),     # NaN fails every comparison, so check it explicitly
    ({"bhk": float("nan")}, "BHK"),
])
def test_invalid_input_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        predict(**changes)


def test_all_problems_reported_together():
    with pytest.raises(ValueError) as error:
        predict(location="Atlantis", total_sqft=-1)
    assert "Unknown location" in str(error.value) and "positive" in str(error.value)


def test_numpy_numbers_are_accepted():
    import numpy as np
    assert predict(total_sqft=np.float64(1200), bhk=np.int64(2), bath=np.int64(2))["price_lakhs"] > 0


def test_format_inr():
    assert format_inr(85.43) == "Rs 85.4 Lakh"
    assert format_inr(125) == "Rs 1.25 Crore"
