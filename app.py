"""PropValue - Bengaluru house price estimator (Streamlit entry point).

Run from the project folder:  streamlit run app.py

This file only sets up navigation. Each page is a short script in app_pages/,
and all data/model logic lives in src/ so the app never trains anything.
"""
import streamlit as st

st.set_page_config(page_icon=":material/home_work:", layout="centered")

page = st.navigation(
    [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True,
                help="What PropValue does, how it works, and its limits."),
        st.Page("app_pages/predict.py", title="Estimate a price", icon=":material/calculate:",
                help="Enter a property's location, size and rooms to get an estimated asking price."),
        st.Page("app_pages/model_info.py", title="Model info", icon=":material/model_training:",
                help="Which algorithm was chosen, how it was compared, and how accurate it is on unseen data."),
        st.Page("app_pages/insights.py", title="Data insights", icon=":material/insights:",
                help="Charts from the training data: price spread, location, area and BHK patterns."),
    ],
    position="top",
)
page.run()
