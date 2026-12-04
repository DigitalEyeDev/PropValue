"""Cleaning functions for the Bengaluru house price dataset.

Every rule here looks at one row at a time (or only fixes spelling) and never uses the
price to decide anything, so it is safe to run BEFORE the train/test split.
Anything that learns from the data (encoding locations, grouping rare ones) happens
later, inside the model pipeline, on the training set only.

Run from the project folder:  python src/data_preprocessing.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent  # project folder, wherever we run from
RAW_PATH = ROOT / "data" / "raw" / "Bengaluru_House_Data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

FEATURES = ["location", "area_type", "total_sqft", "bhk", "bath"]
TARGET = "price"  # in lakhs (1 lakh = Rs 1,00,000)

MIN_SQFT_PER_BHK = 300  # below this a bedroom cannot physically fit
MAX_EXTRA_BATHS = 2     # more than BHK + 2 bathrooms is treated as a data error


def parse_sqft(value):
    """Convert a total_sqft text value to a number.

    '1200'        -> 1200.0
    '1133 - 1384' -> 1258.5  (midpoint of the range)
    '34.46Sq. Meter', '5Acres', ... -> NaN (other units are dropped, not guessed)
    """
    parts = str(value).split(" - ")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        return np.nan
    return sum(numbers) / len(numbers)


def clean_location(name):
    """Tidy one location name.

    '  Sarjapur  Road ' -> 'Sarjapur Road'   (trim + collapse inner spaces)
    '1Kasavanhalli'     -> 'Kasavanhalli'    (junk digit glued to a word)
    '1st Phase JP Nagar', '1A Block Koramangala' and '4 Bedroom Farm House' are left alone.
    """
    name = " ".join(str(name).split())
    return re.sub(r"^\d+\s?(?!Bedroom)(?=[A-Z][a-z])", "", name)


def clean_data(df, verbose=False):
    """Apply every cleaning rule and return a table with FEATURES + TARGET columns."""

    def log(step, data):
        if verbose:
            print(f"{step:<45} {len(data):>6} rows")

    log("Raw data", df)

    df = df.drop_duplicates()
    log("After removing exact duplicates", df)

    # Keep only the columns we need (area_type kept to test as a feature), then drop rows with any of them missing.
    df = df[["location", "area_type", "size", "total_sqft", "bath", "price"]].dropna().copy()
    log("After dropping rows with missing values", df)

    # Location: tidy each name, then make spelling variants that differ only in
    # upper/lower case use their most common spelling ('Whitefield', 'whitefield').
    df["location"] = df["location"].apply(clean_location)
    key = df["location"].str.lower()
    most_common_spelling = df.groupby(key)["location"].agg(lambda s: s.mode()[0])
    df["location"] = key.map(most_common_spelling)

    # Area type: 'Super built-up  Area' -> 'Super built-up Area' (double space in raw data)
    df["area_type"] = df["area_type"].str.split().str.join(" ")

    # Size: '3 BHK' or '3 Bedroom' -> 3
    df["bhk"] = df["size"].str.split().str[0].astype(int)

    # Area: numbers and ranges become numbers, other units become NaN and are dropped.
    df["total_sqft"] = df["total_sqft"].apply(parse_sqft)
    df = df.dropna(subset=["total_sqft"])
    log("After dropping area values in other units", df)

    df = df[df["total_sqft"] / df["bhk"] >= MIN_SQFT_PER_BHK]
    log(f"After removing < {MIN_SQFT_PER_BHK} sqft per bedroom", df)

    df = df[df["bath"] <= df["bhk"] + MAX_EXTRA_BATHS]
    log(f"After removing bathrooms > BHK + {MAX_EXTRA_BATHS}", df)

    df["bath"] = df["bath"].astype(int)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def split_data(df, test_size=0.2, random_state=42):
    """Random 80/20 train/test split. random_state makes it the same every run."""
    return train_test_split(df, test_size=test_size, random_state=random_state)


def remove_price_outliers(train, low=0.01, high=0.99):
    """Drop training rows whose price per sqft is in the extreme 1% at either end.

    This rule uses the price (our target), so it is fitted on and applied to the
    TRAINING set only. The test set keeps every row: at prediction time we do not
    know the price, so we could never filter real inputs this way.
    Returns the filtered training set and the (lower, upper) cut-offs in Rs/sqft.
    """
    price_per_sqft = train[TARGET] * 100000 / train["total_sqft"]
    lower, upper = price_per_sqft.quantile([low, high])
    return train[price_per_sqft.between(lower, upper)], (lower, upper)


def main():
    raw = pd.read_csv(RAW_PATH)
    clean = clean_data(raw, verbose=True)
    train, test = split_data(clean)
    train, (lower, upper) = remove_price_outliers(train)
    print(f"Training price-per-sqft kept between Rs {lower:,.0f} and Rs {upper:,.0f}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    print(f"\nSaved {len(train)} training rows and {len(test)} test rows to {PROCESSED_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
