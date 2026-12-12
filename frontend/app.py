"""Steam Indie Launch Advisor: Streamlit frontend.

Run locally:  streamlit run frontend/app.py   (the backend must be running; see BACKEND_URL in api.py)
"""
import streamlit as st

import api

st.set_page_config(page_title="Steam Launch Advisor", page_icon="🎮", layout="wide")

pages = st.navigation([
    st.Page("views/agent.py", title="Agent", icon="🧭", default=True),
    st.Page("views/evaluate.py", title="Evaluate a game", icon="🎯"),
    st.Page("views/ask.py", title="Ask about Steam rules", icon="📚"),
    st.Page("views/history.py", title="Saved plans", icon="🗂️"),
])

with st.sidebar:
    st.markdown("### 🎮 Steam Launch Advisor")
    st.caption("Launch planning for indie games: a model trained on 90,000 Steam releases, "
               "the official Steamworks documentation and an AI agent.")
    try:
        status = api.health()
        st.caption(f"🟢 Backend online · model v{status['model_version']}"
                   + ("" if status["rag_configured"] else " · ⚠️ LLM not configured"))
    except api.APIError:
        st.caption(f"🔴 Backend offline ({api.BACKEND_URL})")

pages.run()
