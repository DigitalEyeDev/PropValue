import json

import pandas as pd
import streamlit as st

from src.predict import MAX_BHK, MAX_SQFT, format_inr, known_area_types, known_locations, predict_price
from src.data_preprocessing import MIN_SQFT_PER_BHK
from src.train_model import METRICS_PATH

typical_error = json.loads(METRICS_PATH.read_text())["test"]["median_pct_error"] / 100

st.title("Estimate a price", icon=":material/calculate:")
st.caption("Fill in the property details and select **Estimate price**.")

locations = known_locations()
with st.form("property"):
    location = st.selectbox("Location", locations, index=locations.index("Whitefield"), key="location",
                            help="Only locations that appear in the training data are listed.")
    area_type = st.segmented_control(
        "Area type", known_area_types(), default="Super built-up Area", required=True, key="area_type",
        format_func=lambda a: a.replace(" Area", ""),
        help="How the area is measured. Super built-up includes common areas (typical for apartments); "
             "Plot is the land area (typical for independent houses); Carpet is the usable floor area.",
    )
    total_sqft = st.number_input("Total area (sqft)", min_value=1, max_value=MAX_SQFT, value=1200, step=50,
                                 key="total_sqft",
                                 help=f"At least {MIN_SQFT_PER_BHK} sqft per bedroom, at most {MAX_SQFT:,} sqft.")
    with st.container(horizontal=True):
        bhk = st.selectbox("Bedrooms (BHK)", list(range(1, MAX_BHK + 1)), index=1, key="bhk")
        bath = st.selectbox("Bathrooms", list(range(1, MAX_BHK + 3)), index=1, key="bath",
                            help="At most 2 more bathrooms than bedrooms.")
    submitted = st.form_submit_button("Estimate price", type="primary", icon=":material/calculate:", key="submit")

if submitted:
    try:
        result = predict_price(location, area_type, total_sqft, bhk, bath)
    except ValueError as error:
        st.error(str(error), title="Please check the property details", icon=":material/error:")
        st.stop()

    price = result["price_lakhs"]
    with st.container(horizontal=True):
        st.metric("Estimated asking price", format_inr(price), border=True, height="stretch")
        st.metric("Price per sqft", f"Rs {result['price_per_sqft']:,.0f}", border=True, height="stretch")
    st.markdown(
        f"Typical range: **{format_inr(price * (1 - typical_error))} – {format_inr(price * (1 + typical_error))}** "
        f"(±{typical_error:.0%}, the model's median error on unseen listings)."
    )

    for warning in result["warnings"]:
        st.warning(warning, icon=":material/warning:")
    if price >= 200:
        st.warning("On unseen test listings the model tended to **under-estimate** homes above Rs 2 crore, "
                   "and by much more above Rs 5 crore. Treat this estimate as a lower bound.",
                   icon=":material/warning:")

    details = result["input"]
    st.subheader("Property details")
    st.table(
        pd.DataFrame({"Detail": ["Location", "Area type", "Total area", "Bedrooms", "Bathrooms"],
                      "Value": [details["location"], details["area_type"], f"{details['total_sqft']:,.0f} sqft",
                                f"{details['bhk']} BHK", str(details["bath"])]}),
        hide_index=True, alt="Property details used for this estimate",
    )
    st.caption("This is a model-generated estimate of the **advertised asking price**, based on listings that are "
               "several years old. It is not a guaranteed market price or a professional valuation.")
