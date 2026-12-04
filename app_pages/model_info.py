import json

import pandas as pd
import streamlit as st

from src.data_preprocessing import ROOT
from src.train_model import METRICS_PATH

metrics = json.loads(METRICS_PATH.read_text())
test = metrics["test"]
cv = pd.DataFrame(metrics["cross_validation"])
FIGURES = ROOT / "reports" / "figures"

st.title("Model info", icon=":material/model_training:")
st.caption("How the model was chosen and how accurate it is on listings it never saw.")

st.subheader("Selected model")
selected = metrics["selected"]
st.markdown(
    f"**{selected['model']}** (100 decision trees whose predictions are averaged), trained on "
    f"**{metrics['training_rows']:,}** listings to predict **{selected['target']}** from: "
    + ", ".join(f"`{f}`" for f in selected["features"]) + "."
)
st.caption(f"Selection rule, fixed before seeing results: {metrics['selection_rule']}.")

st.subheader("Accuracy on unseen test listings")
with st.container(horizontal=True):
    st.metric("MAE", f"{test['MAE']:.1f} lakh", border=True, height="stretch",
              help="Mean absolute error: on average, estimates were off by this many lakhs.")
    st.metric("RMSE", f"{test['RMSE']:.1f} lakh", border=True, height="stretch",
              help="Root mean squared error: like MAE, but large misses count much more.")
    st.metric("R²", f"{test['R2']:.2f}", border=True, height="stretch",
              help="Share of the variation in prices that the model explains (1 = perfect, 0 = no better than the average).")
    st.metric("Median error", f"{test['median_pct_error']:.1f}%", border=True, height="stretch",
              help="Half of estimates were closer than this to the actual listed price.")
st.caption(
    f"Scored once on {metrics['test_rows']:,} test listings kept aside from the start. RMSE is much larger than MAE "
    "because a few extreme listings (about 2% of the test set) cause most of the large errors."
)

st.subheader("Algorithms compared")
st.markdown(
    "Each algorithm was scored with **5-fold cross-validation** on the training set, with and without the "
    "`area_type` feature, and predicting either price or log(price). The best version of each:"
)
best = cv.loc[cv.groupby("model")["MAE"].idxmin()].sort_values("MAE")
st.dataframe(
    best[["model", "features", "target", "MAE", "RMSE", "R2"]].rename(
        columns={"model": "Algorithm", "features": "Features", "target": "Target",
                 "MAE": "MAE (lakh)", "RMSE": "RMSE (lakh)", "R2": "R²"}),
    hide_index=True, alt="Random Forest has the lowest cross-validated MAE of the three algorithms",
)
with st.expander("All 12 cross-validation runs"):
    st.dataframe(cv, hide_index=True, alt="Cross-validation scores for every algorithm, feature set and target")

st.subheader("Where the model is right and wrong")
st.image(FIGURES / "actual_vs_predicted.png", width="stretch",
         alt="Most test estimates sit close to the actual price; expensive homes fall below the line, meaning they are under-estimated")
st.image(FIGURES / "error_by_price_range.png", width="stretch",
         alt="Typical error is 14 to 16 percent between 50 lakh and 2 crore, rising to about 50 percent above 5 crore, where homes are under-estimated")

st.subheader("Dataset")
st.markdown(
    """
- **Source:** [Bengaluru House Price Data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)
  on Kaggle (originally from a MachineHack competition).
- **What the prices are:** advertised **listing** prices in lakhs, not registered sale prices.
- **Size:** 13,320 raw listings → 11,928 after cleaning → split 80/20 into training and test sets.
- **Cleaning:** removed exact duplicates, rows with missing values, areas in other units, homes with under
  300 sqft per bedroom or more than 2 extra bathrooms. The extreme 1% of price per sqft at each end was removed
  from the training set only.
"""
)

st.subheader("Limitations")
st.markdown(
    """
- Trained on listing prices from a dataset that is several years old.
- Luxury homes are under-estimated; very cheap homes are slightly over-estimated.
- Locations with fewer than 10 listings in the training data have roughly double the typical error.
- Floor, building age, amenities and exact address are not in the data, so they cannot affect the estimate.
"""
)
