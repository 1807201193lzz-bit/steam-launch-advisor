"""Saved launch plans (MongoDB) with their calendar and PDF report."""
import pandas as pd
import streamlit as st

import api
import ui

st.title("🗂️ Saved launch plans")

try:
    plans = api.list_plans()
except api.APIError as exc:
    ui.show_error(exc)
    st.stop()

if not plans:
    st.info("No plans yet. Ask the agent for a launch plan and confirm it to save one.")
    st.stop()

rows = pd.DataFrame([{"created (UTC)": p["created_at"][:16].replace("T", " "), "game": p["game_name"],
                      "probability": p["prediction"]["success_probability"], "risk": p["prediction"]["risk_level"],
                      "plan": p["plan"]["headline"], "id": p["id"]} for p in plans])
st.dataframe(rows, hide_index=True, use_container_width=True,
             column_config={"probability": st.column_config.NumberColumn("success chance", format="percent")})

labels = {p["id"]: f"{p['game_name']} · {p['created_at'][:10]} · {p['id']}" for p in plans}
plan_id = st.selectbox("Open a plan", list(labels), format_func=labels.get)
if plan_id:
    try:
        plan = api.get_plan(plan_id)
    except api.APIError as exc:
        ui.show_error(exc)
        st.stop()
    ui.plan_downloads(plan_id, key="history")
    ui.plan_view(plan)
