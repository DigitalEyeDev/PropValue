"""Tests for src/train_model.py.  Run from the project folder:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.train_model import build_pipeline, make_models


def tiny_training_data():
    """30 synthetic listings: 'Big Area' (15), 'Mid Area' (12) and 'Rare Area' (3, below the
    min_frequency of 10, so it is grouped as infrequent). Price grows with area."""
    rng = np.random.default_rng(0)
    locations = ["Big Area"] * 15 + ["Mid Area"] * 12 + ["Rare Area"] * 3
    sqft = rng.uniform(800, 3000, size=30)
    return pd.DataFrame({
        "location": locations,
        "area_type": ["Super built-up Area"] * 20 + ["Plot Area"] * 10,
        "total_sqft": sqft,
        "bhk": (sqft // 700).astype(int) + 1,
        "bath": (sqft // 900).astype(int) + 1,
        "price": sqft * 0.06,
    })


@pytest.mark.parametrize("model_name", ["Linear Regression", "Decision Tree", "Random Forest"])
@pytest.mark.parametrize("log_target", [False, True])
def test_pipeline_handles_unseen_location(model_name, log_target):
    train = tiny_training_data()
    categorical = ["location", "area_type"]
    features = categorical + ["total_sqft", "bhk", "bath"]
    pipeline = build_pipeline(make_models()[model_name], categorical, log_target)
    pipeline.fit(train[features], train["price"])

    new = pd.DataFrame([{"location": "Never Seen Layout", "area_type": "Plot Area",
                         "total_sqft": 1500.0, "bhk": 3, "bath": 2}])
    prediction = pipeline.predict(new[features])

    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0]) and prediction[0] > 0


def test_evaluate_perfect_and_imperfect_model():
    from sklearn.linear_model import LinearRegression
    from src.train_model import evaluate

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    perfect = LinearRegression().fit(X, y)                 # y = 10x exactly
    scores = evaluate(perfect, X, y)
    assert scores["MAE"] == pytest.approx(0, abs=1e-9)
    assert scores["R2"] == pytest.approx(1)

    off_by_10_percent = LinearRegression().fit(X, y * 1.1)  # always predicts 10% too high
    scores = evaluate(off_by_10_percent, X, y)
    assert scores["MAE"] == pytest.approx(2.5)               # mean of 1, 2, 3, 4
    assert scores["median_pct_error"] == pytest.approx(10)
    assert scores["RMSE"] >= scores["MAE"]
