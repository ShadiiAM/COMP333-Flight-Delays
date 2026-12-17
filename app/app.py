"""Flight delay risk: Streamlit web app for the COMP 333 project.

Run from the project root:  uv run streamlit run app/app.py
Needs models/ (scripts/train_model.py) and app/data/ (scripts/export_app_data.py).
"""

import streamlit as st

from common import CSS

st.set_page_config(page_title="Flight delay risk", page_icon=":material/flight_takeoff:", layout="wide")
st.html(CSS)

pages = [
    st.Page("views/predict.py", title="Predict", icon=":material/flight_takeoff:", default=True),
    st.Page("views/explore.py", title="Explore", icon=":material/bar_chart:"),
    st.Page("views/model.py", title="Model", icon=":material/insights:"),
]
st.navigation(pages, position="top").run()
