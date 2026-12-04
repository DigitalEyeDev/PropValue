import streamlit as st

from src.data_preprocessing import ROOT

FIGURES = ROOT / "reports" / "figures"

st.title("Data insights", icon=":material/insights:")
st.caption("Patterns in the 9,350 training listings (the test set was kept unseen). Prices are in lakhs: 100 lakh = Rs 1 crore.")

st.subheader("Price distribution")
st.image(FIGURES / "price_distribution.png", width="stretch",
         alt="Prices are strongly right-skewed: most listings are under 1 crore, with a long tail of expensive homes")
st.markdown(
    "Most homes are cheap-to-mid priced: the **median is 70 lakh** and **69%** of listings are under Rs 1 crore. "
    "A long tail of expensive homes pulls the average up to 106 lakh, so the median is the better 'typical' price."
)

st.subheader("Location comparison")
st.image(FIGURES / "location_prices.png", width="stretch",
         alt="Rajaji Nagar's median price per sqft is about 4.7 times Chandapura's")
st.markdown(
    "Among locations with at least 20 listings, the most expensive (**Rajaji Nagar, about Rs 13,900/sqft**) "
    "costs about **4.7×** the least expensive (**Chandapura, about Rs 2,900/sqft**). Established central areas "
    "are the priciest; outskirts such as Anekal, Attibele and Electronic City Phase II are the cheapest."
)

st.subheader("Area vs price")
st.image(FIGURES / "area_vs_price.png", width="stretch",
         alt="Price rises with area, but homes of the same size vary widely in price")
st.markdown(
    "Bigger homes cost more (correlation **0.81**), but the spread is wide: homes of 1,000–1,200 sqft range "
    "from about **33 to 125 lakh**. Location explains much of that difference."
)

st.subheader("BHK analysis")
st.image(FIGURES / "bhk_vs_price.png", width="stretch",
         alt="Median price climbs from 35 lakh for 1 BHK to 90 lakh for 3 BHK, then jumps to 220 lakh for 4 BHK")
st.markdown(
    "Median price rises from **35 lakh (1 BHK)** to **90 lakh (3 BHK)**, then jumps to **220 lakh (4 BHK)**. "
    "The jump is mostly because 4+ BHK listings are larger and are often independent houses on plots rather "
    "than apartments. The 6+ group has few listings, so its dip is not a reliable trend."
)
