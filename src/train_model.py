"""Train and compare three regression models with 5-fold cross-validation,
save the best one, and evaluate it once on the test set.

Model selection uses the TRAINING set only. The test set is used once, at the very
end, to report the final score of the model that was already chosen.

Run from the project folder:  python -m src.train_model
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.data_preprocessing import PROCESSED_DIR, ROOT, TARGET

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

NUMERIC_FEATURES = ["total_sqft", "bhk", "bath"]
MIN_CATEGORY_COUNT = 10  # locations with fewer training listings are grouped as "infrequent"

# The two feature sets we compare: the 4 inputs from the brief, and the same plus area_type.
FEATURE_SETS = {
    "4 features": ["location"],
    "4 features + area_type": ["location", "area_type"],
}


def make_models():
    """A fresh, unfitted copy of each model (fitting changes a model, so never reuse one)."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }


def build_pipeline(model, categorical_features, log_target=False):
    """Encoder + model in one object, so training and prediction always preprocess the same way.

    - Text columns are one-hot encoded. Categories seen fewer than MIN_CATEGORY_COUNT
      times in training are merged into one "infrequent" column, and categories never
      seen in training (e.g. a new location) are treated as infrequent too.
    - log_target=True builds a "log-log" model: it trains on log(price), uses log(area),
      and converts predictions back to lakhs with exp(). Logging the area as well stops
      Linear Regression from predicting exponentially huge prices for huge areas.
      (Tree models give the same splits either way, since log keeps the order of values.)
    - bhk and bath pass through unchanged.
    """
    area_step = FunctionTransformer(np.log, feature_names_out="one-to-one") if log_target else "passthrough"
    preprocess = ColumnTransformer([
        ("categories", OneHotEncoder(min_frequency=MIN_CATEGORY_COUNT, handle_unknown="infrequent_if_exist",
                                     sparse_output=False), categorical_features),  # dense = faster trees
        ("area", area_step, ["total_sqft"]),
        ("numbers", "passthrough", ["bhk", "bath"]),
    ])
    pipeline = Pipeline([("preprocess", preprocess), ("model", model)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)
    return pipeline


CV = KFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def cross_validate_pipeline(pipeline, X, y):
    """Average MAE, RMSE and R² over 5 folds. Also returns training R² to spot overfitting.

    scikit-learn reports errors as negative numbers (so that 'higher is always better'),
    which is why MAE and RMSE are flipped back with a minus sign.
    """
    scores = cross_validate(pipeline, X, y, cv=CV, scoring=SCORING, return_train_score=True)
    return {
        "MAE": -scores["test_MAE"].mean(),
        "RMSE": -scores["test_RMSE"].mean(),
        "R2": scores["test_R2"].mean(),
        "train_R2": scores["train_R2"].mean(),
    }


def compare_models(train):
    """Cross-validate every model x feature set x target form. Returns one row per combination."""
    y = train[TARGET]
    rows = []
    for feature_set, categorical in FEATURE_SETS.items():
        X = train[categorical + NUMERIC_FEATURES]
        for log_target in (False, True):
            for name, model in make_models().items():
                result = cross_validate_pipeline(build_pipeline(model, categorical, log_target), X, y)
                rows.append({"model": name, "features": feature_set,
                             "target": "log(price)" if log_target else "price", **result})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def evaluate(model, X, y):
    """Score a fitted model on data it was not trained on.

    MAE / RMSE are in lakhs. median_pct_error is the typical error as a percentage of
    the actual price (half the predictions are closer than this, half further away).
    """
    predicted = model.predict(X)
    return {
        "MAE": mean_absolute_error(y, predicted),
        "RMSE": root_mean_squared_error(y, predicted),
        "R2": r2_score(y, predicted),
        "median_pct_error": float(np.median(np.abs(predicted - y) / y) * 100),
    }


def main():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    results = compare_models(train)
    print("5-fold cross-validation on the training set (errors in lakhs):")
    print(results.round(3).to_string(index=False))

    # Selection rule, fixed in advance: lowest cross-validated MAE.
    best = results.iloc[0]
    categorical = FEATURE_SETS[best["features"]]
    pipeline = build_pipeline(make_models()[best["model"]], categorical,
                              log_target=best["target"] == "log(price)")
    pipeline.fit(train[categorical + NUMERIC_FEATURES], train[TARGET])

    # The model is now fixed. Only now do we open the test set, once, to report its score.
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    test_scores = evaluate(pipeline, test[categorical + NUMERIC_FEATURES], test[TARGET])

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)  # ~17 MB instead of ~67 MB, small enough for GitHub
    metrics = {
        "selected": {"model": best["model"], "features": categorical + NUMERIC_FEATURES,
                     "target": best["target"]},
        "selection_rule": "lowest 5-fold cross-validated MAE on the training set",
        "training_rows": len(train),
        "test_rows": len(test),
        "test": {name: round(value, 3) for name, value in test_scores.items()},
        "cross_validation": results.round(3).to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSelected: {best['model']} | {best['features']} | target = {best['target']}")
    print("Test set: " + "  ".join(f"{name} {value:.3f}" for name, value in test_scores.items()))
    print(f"Saved {MODEL_PATH.name} and {METRICS_PATH.name} to {MODEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
