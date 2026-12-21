"""History stored in MongoDB: confirmed launch plans, and the log of predictions and questions."""
import pandas as pd
import streamlit as st

import api
import ui

ui.page_header("MongoDB records", "History", glyph="db", subtitle=
               "Saved launch plans and every prediction and documentation question, read from MongoDB through the "
               "backend API.")

try:
    plans = api.list_plans()
    log = api.list_requests(100)
except api.APIError as exc:
    ui.show_error(exc)
    st.stop()

by_agent = sum(r["client"] == "agent" for r in log)
ui.stat_tiles([("flag", str(len(plans)), "Launch plans saved"),
               ("layers", str(len(log)), "Recent requests logged"),
               ("chart", str(sum(r["type"] == "predict" for r in log)), "Predictions"),
               ("bot", str(by_agent), "Predictions by the agent's tool")])

plans_tab, log_tab = st.tabs([":material/description: Launch plans", ":material/receipt_long: Request log"])

with plans_tab:
    if not plans:
        st.info("No plans yet. Ask the agent for a launch plan and approve it to save one.", icon=":material/info:")
    else:
        rows = pd.DataFrame([{"created (UTC)": p["created_at"][:16].replace("T", " "), "game": p["game_name"],
                              "probability": p["prediction"]["success_probability"],
                              "outlook": ui.outlook_label(p["prediction"]["risk_level"]), "plan": p["plan"]["headline"],
                              "id": p["id"]} for p in plans])
        st.dataframe(rows, hide_index=True, use_container_width=True,
                     column_config={"probability": st.column_config.ProgressColumn(
                         "success chance", format="percent", min_value=0, max_value=1)})
        labels = {p["id"]: f"{p['game_name']} · {p['created_at'][:10]} · {p['id']}" for p in plans}
        plan_id = st.selectbox("Open a plan", list(labels), format_func=labels.get)
        if plan_id:
            try:
                plan = api.get_plan(plan_id)
            except api.APIError as exc:
                ui.show_error(exc)
            else:
                ui.plan_downloads(plan_id, key="history")
                ui.plan_view(plan)

with log_tab:
    st.caption("Who sent each request: the web UI (ui), the agent's prediction tool (agent) or a direct API call (api).")
    if not log:
        st.info("No requests recorded yet.", icon=":material/info:")
    else:
        def summary(r):
            if r["type"] == "predict":
                g, res = r["request"], r["response"]
                return (f"${g.get('price', 0):.2f} · {', '.join(g.get('genres', [])[:3])} → "
                        f"{res['success_probability']:.0%} ({ui.outlook_label(res['risk_level'])})")
            res = r["response"]
            return f"{r['request']['question']} → {'refused' if res['refused'] else str(len(res['citations'])) + ' citation(s)'}"

        st.dataframe(pd.DataFrame([{"time (UTC)": r["created_at"][:19].replace("T", " "), "type": r["type"],
                                    "from": r["client"], "request → result": summary(r)} for r in log]),
                     hide_index=True, use_container_width=True)
