"""Steam Indie Launch Advisor: Streamlit frontend.

Run locally from this folder, so Streamlit picks up .streamlit/config.toml (the theme):
    cd frontend; streamlit run app.py      (the backend must be running; see BACKEND_URL in api.py)
"""
import streamlit as st

import ui

st.set_page_config(page_title="Steam Launch Advisor", page_icon=":material/rocket_launch:", layout="wide")
ui.inject_css()

pages = st.navigation({
    "Advisor": [
        st.Page("views/agent.py", title="Launch agent", icon=":material/smart_toy:", default=True),
        st.Page("views/evaluate.py", title="Evaluate a game", icon=":material/query_stats:"),
    ],
    "Explore": [
        st.Page("views/market.py", title="Market insights", icon=":material/insights:"),
        st.Page("views/ask.py", title="Ask about Steam rules", icon=":material/menu_book:"),
    ],
    "Records": [
        st.Page("views/history.py", title="History", icon=":material/history:"),
    ],
})

with st.sidebar:
    ui.sidebar_brand()

pages.run()
