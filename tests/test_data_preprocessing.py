"""Tests for src/data_preprocessing.py.  Run from the project folder:  python -m pytest"""
import math

import pandas as pd

from src.data_preprocessing import clean_data, clean_location, parse_sqft, remove_price_outliers


def test_parse_sqft():
    assert parse_sqft("1200") == 1200.0
    assert parse_sqft("1133 - 1384") == 1258.5
    assert math.isnan(parse_sqft("34.46Sq. Meter"))
    assert math.isnan(parse_sqft("5Acres"))


def test_clean_location():
    assert clean_location("  Sarjapur  Road ") == "Sarjapur Road"
    assert clean_location("1Kasavanhalli") == "Kasavanhalli"
    assert clean_location("1 Giri Nagar") == "Giri Nagar"
    # real names that start with a digit must survive
    assert clean_location("1st Phase JP Nagar") == "1st Phase JP Nagar"
    assert clean_location("1A Block Koramangala") == "1A Block Koramangala"
    assert clean_location("4 Bedroom Farm House in Bagalur") == "4 Bedroom Farm House in Bagalur"


def test_clean_data():
    raw = pd.DataFrame({
        "area_type": ["Plot  Area"] * 8,
        "availability": ["Ready To Move"] * 8,
        "location": ["Whitefield", "Whitefield", "whitefield ", None, "Hebbal", "Hebbal", "Hebbal", "Hebbal"],
        "size": ["2 BHK", "2 BHK", "3 Bedroom", "2 BHK", "2 BHK", "6 BHK", "2 BHK", "2 BHK"],
        "society": [None] * 8,
        "total_sqft": ["1000", "1000", "1500 - 1700", "1000", "50Sq. Meter", "1000", "1200", "1100"],
        "bath": [2, 2, 3, 2, 2, 6, 5, None],
        "balcony": [1] * 8,
        "price": [50.0, 50.0, 90.0, 40.0, 30.0, 80.0, 60.0, 55.0],
    })
    clean = clean_data(raw)

    # row 1 duplicate, row 3 missing location, row 4 other unit, row 5 < 300 sqft/BHK,
    # row 6 too many bathrooms, row 7 missing bath -> only rows 0 and 2 survive
    assert list(clean.columns) == ["location", "area_type", "total_sqft", "bhk", "bath", "price"]
    assert list(clean["area_type"]) == ["Plot Area", "Plot Area"]       # double space collapsed
    assert len(clean) == 2
    assert clean.isna().sum().sum() == 0
    assert list(clean["location"]) == ["Whitefield", "Whitefield"]  # case + spaces unified
    assert list(clean["bhk"]) == [2, 3]                                 # "3 Bedroom" -> 3
    assert list(clean["total_sqft"]) == [1000.0, 1600.0]                # range -> midpoint


def test_remove_price_outliers():
    # 100 listings at Rs 5,000/sqft plus one absurd Rs 1,00,000/sqft listing
    train = pd.DataFrame({"total_sqft": [1000.0] * 101, "price": [50.0] * 100 + [1000.0]})
    filtered, (lower, upper) = remove_price_outliers(train)
    assert len(filtered) == 100
    assert filtered["price"].max() == 50.0
