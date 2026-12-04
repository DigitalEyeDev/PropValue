import json

import streamlit as st

from src.predict import known_locations
from src.train_model import METRICS_PATH

metrics = json.loads(METRICS_PATH.read_text())

st.title("PropValue", icon=":material/home_work:")
st.caption("Bengaluru house price estimator · a machine learning project")

st.markdown(
    "PropValue gives a **rough estimate of the asking price** of a home in Bengaluru, based on its "
    "location, area type, size, bedrooms and bathrooms. It learned from thousands of real property "
    "listings using a Random Forest regression model."
)

with st.container(horizontal=True):
    st.metric("Listings learned from", f"{metrics['training_rows']:,}", border=True, height="stretch")
    st.metric("Locations covered", f"{len(known_locations()):,}", border=True, height="stretch")
    st.metric("Typical error on unseen homes", f"±{metrics['test']['median_pct_error']:.0f}%",
              border=True, height="stretch",
              help="Median percentage error on the 2,386 test listings the model never saw during training.")

st.subheader("How it works")
st.markdown(
    """
1. **Data** — about 13,000 Bengaluru property listings from a public Kaggle dataset.
2. **Cleaning** — duplicates, impossible values (e.g. 43 bedrooms in 2,400 sqft) and unusable areas were removed.
3. **Training** — Linear Regression, a Decision Tree and a Random Forest were compared with 5-fold
   cross-validation. The Random Forest had the lowest typical error.
4. **Testing** — the chosen model was scored once on listings it had never seen.
5. **Estimating** — your inputs are checked with the same rules, then passed to the saved model.
"""
)

st.warning(
    "Estimates are based on **advertised listing prices** from a dataset that is several years old — "
    "not on actual sale prices or today's market. Half of estimates on unseen listings were off by more than "
    f"{metrics['test']['median_pct_error']:.0f}%, and the model is much less accurate for luxury homes and "
    "rarely-listed locations. Use it as a rough guide only, not as a valuation or financial advice.",
    title="Indicative estimates, not valuations",
    icon=":material/info:",
)
