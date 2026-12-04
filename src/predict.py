"""Predict the price of one property with the saved model.

The model is loaded from disk once and reused; it is never retrained here.
Inputs are checked with the same rules used to clean the training data, so the model
is only asked about the kind of homes it has learned from.

Run a demo from the project folder:  python -m src.predict
"""
import math
import numbers
from functools import lru_cache

import joblib
import pandas as pd

from src.data_preprocessing import FEATURES, MAX_EXTRA_BATHS, MIN_SQFT_PER_BHK, clean_location
from src.train_model import MODEL_PATH

# Input limits, taken from the training data (see notebooks/05 and the Milestone 7 notes):
MAX_SQFT = 10_000  # 99.9% of training homes are smaller; only 7 are larger
MAX_BHK = 8        # 9+ BHK have fewer than 10 training listings each


@lru_cache(maxsize=1)
def load_model():
    """Load the saved pipeline once; later calls return the same object from memory."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train it first: python -m src.train_model")
    return joblib.load(MODEL_PATH)


def _location_encoder():
    """The fitted one-hot encoder inside the saved model (the single source of known categories)."""
    return load_model().regressor_.named_steps["preprocess"].named_transformers_["categories"]


def known_locations():
    """Every location in the training data, sorted, for the app's dropdown."""
    return sorted(_location_encoder().categories_[0])


def rare_locations():
    """Locations with fewer than 10 training listings: the model groups them together,
    so their estimates are less reliable (about double the typical error, Milestone 6)."""
    return set(_location_encoder().infrequent_categories_[0])


def known_area_types():
    return sorted(_location_encoder().categories_[1])


def _is_number(value):
    """True for real, finite numbers. Rejects text, True/False, NaN and infinity."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_input(location, area_type, total_sqft, bhk, bath):
    """Return a list of problems with the input (an empty list means the input is valid)."""
    errors = []
    if not isinstance(location, str) or match_location(location) is None:
        errors.append(f"Unknown location {location!r}. Please choose a location from the list.")
    if area_type not in known_area_types():
        errors.append(f"Area type must be one of: {', '.join(known_area_types())}.")

    if not _is_number(bhk) or bhk != int(bhk) or not 1 <= bhk <= MAX_BHK:
        errors.append(f"BHK must be a whole number from 1 to {MAX_BHK}.")
    if not _is_number(bath) or bath != int(bath) or bath < 1:
        errors.append("Bathrooms must be a whole number of at least 1.")
    elif _is_number(bhk) and bath > bhk + MAX_EXTRA_BATHS:
        errors.append(f"At most {MAX_EXTRA_BATHS} more bathrooms than bedrooms (max {int(bhk) + MAX_EXTRA_BATHS} for {int(bhk)} BHK).")

    if not _is_number(total_sqft) or total_sqft <= 0:
        errors.append("Area must be a positive number of square feet.")
    elif total_sqft > MAX_SQFT:
        errors.append(f"Area must be at most {MAX_SQFT:,} sqft (larger homes are too rare in the data).")
    elif _is_number(bhk) and bhk >= 1 and total_sqft / bhk < MIN_SQFT_PER_BHK:
        errors.append(f"Area is too small for {int(bhk)} BHK: needs at least {MIN_SQFT_PER_BHK * int(bhk):,} sqft "
                      f"({MIN_SQFT_PER_BHK} sqft per bedroom).")
    return errors


def match_location(name):
    """Find the training spelling of a location, ignoring case and extra spaces.
    'whitefield ' -> 'Whitefield'. Returns None if the location is unknown."""
    lookup = {loc.lower(): loc for loc in known_locations()}
    return lookup.get(clean_location(name).lower())


def predict_price(location, area_type, total_sqft, bhk, bath):
    """Estimate the asking price of one property.

    Raises ValueError (listing every problem) if the input is invalid.
    Returns a dict with the price in lakhs and rupees, price per sqft, the
    cleaned input, and any reliability warnings.
    """
    errors = validate_input(location, area_type, total_sqft, bhk, bath)
    if errors:
        raise ValueError(" ".join(errors))

    row = {"location": match_location(location), "area_type": area_type,
           "total_sqft": float(total_sqft), "bhk": int(bhk), "bath": int(bath)}
    X = pd.DataFrame([row], columns=FEATURES)  # same columns, same order as training
    price_lakhs = float(load_model().predict(X)[0])

    warnings = []
    if row["location"] in rare_locations():
        warnings.append(f"{row['location']} has fewer than 10 listings in the training data, "
                        "so this estimate is less reliable than usual.")
    return {
        "price_lakhs": price_lakhs,
        "price_rupees": price_lakhs * 100_000,
        "price_per_sqft": price_lakhs * 100_000 / row["total_sqft"],
        "input": row,
        "warnings": warnings,
    }


def format_inr(lakhs):
    """85.4 -> 'Rs 85.4 Lakh'; 125 -> 'Rs 1.25 Crore' (1 crore = 100 lakh)."""
    if lakhs >= 100:
        return f"Rs {lakhs / 100:.2f} Crore"
    return f"Rs {lakhs:.1f} Lakh"


if __name__ == "__main__":
    examples = [
        ("Whitefield", "Super built-up Area", 1200, 2, 2),
        ("Rajaji Nagar", "Super built-up Area", 1200, 2, 2),
        ("Rajaji Nagar", "Plot Area", 1200, 2, 2),  # same size, independent house: area_type matters
        ("1st Block BEL Layout", "Built-up Area", 1500, 3, 2),  # rare location -> warning
        ("Whitefield", "Super built-up Area", 500, 3, 2),  # invalid: too small for 3 BHK
    ]
    for example in examples:
        try:
            result = predict_price(*example)
            print(f"{example} -> {format_inr(result['price_lakhs'])} "
                  f"(Rs {result['price_per_sqft']:,.0f}/sqft) {' '.join(result['warnings'])}")
        except ValueError as error:
            print(f"{example} -> rejected: {error}")
