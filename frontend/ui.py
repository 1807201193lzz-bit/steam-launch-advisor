"""Display components shared by the pages."""
from __future__ import annotations

import json
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

import api

# Diverging pair of the chart palette (validated for colour-vision deficiency): blue raises, red lowers.
RAISES, LOWERS = "Raises the chance", "Lowers the chance"
DIVERGING = {"light": ("#257de0", "#ec4647"), "dark": ("#338ced", "#eb6263")}
RISK_BADGE = {"high": ("✅", "High chance", "green"), "moderate": ("⚠️", "Moderate chance", "orange"),
              "low": ("🔻", "Low chance", "red")}


def md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; escape dollar signs in prices."""
    return text.replace("$", "\\$")


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def show_error(exc: Exception) -> None:
    st.error(str(exc), icon="🚫")


# ---------------------------------------------------------------- prediction
def prediction_summary(pred: dict[str, Any]) -> None:
    icon, label, colour = RISK_BADGE[pred["risk_level"]]
    c1, c2 = st.columns(2)
    c1.metric("Success probability", f"{pred['success_probability']:.0%}",
              help="Calibrated chance of reaching at least 100 reviews with 70% or more positive.")
    c2.metric("2023 average", f"{pred['recent_base_rate']:.0%}", help="Share of 2023 releases that succeeded.")
    st.badge(f"{label} (decision threshold {pred['decision_threshold']:.0%})", icon=icon, color=colour)
    st.markdown(f"**Market segment:** {pred['segment']['name']}",
                help="Cluster of similar games found with K-means in the data mining notebook.")
    for warning in pred.get("warnings", []):
        st.caption(f"ℹ️ {warning}")


def factor_chart(pred: dict[str, Any]) -> None:
    """Top SHAP factors as a diverging horizontal bar chart around zero."""
    rows = [{**f, "direction": RAISES if f["impact"] > 0 else LOWERS, "value": str(f["value"])}
            for f in pred["top_positive_factors"] + pred["top_negative_factors"]]
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("impact", ascending=False)
    df["factor"] = df["label"] + " = " + df["value"]
    blue, red = DIVERGING[theme()]
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height={"band": 0.6}).encode(
        x=alt.X("impact:Q", title="Effect on the prediction (SHAP, log-odds)",
                axis=alt.Axis(grid=True, gridOpacity=0.4, tickCount=5)),
        y=alt.Y("factor:N", sort=df["factor"].tolist(), title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=[RAISES, LOWERS], range=[blue, red]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("label:N", title="Factor"), alt.Tooltip("value:N", title="Your value"),
                 alt.Tooltip("impact:Q", title="SHAP impact", format="+.3f"),
                 alt.Tooltip("direction:N", title="Direction")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeWidth=1, opacity=0.6).encode(x="x:Q")
    st.altair_chart((bars + zero).properties(height=34 * len(df) + 40), use_container_width=True)
    with st.expander("Table view"):
        st.dataframe(df[["label", "value", "impact", "direction"]].rename(columns={
            "label": "Factor", "value": "Your value", "impact": "SHAP impact", "direction": "Direction"}),
            hide_index=True, use_container_width=True)
    st.caption("SHAP shows how much each property pushed this game's score up or down compared with an "
               "average game. It explains the model, not the market: correlation, not guaranteed cause.")


# ---------------------------------------------------------------- agent output
def trace_view(trace: list[dict[str, Any]]) -> None:
    if not trace:
        return
    with st.expander(f"Agent steps ({len(trace)})", icon="🧭"):
        for s in trace:
            tool = f"`{s['tool']}`" if s.get("tool") else "_reasoning_"
            status = "❌" if s.get("error") else "✔️"
            st.markdown(f"{status} **{s['step']}** · {tool} · {s.get('ms', 0)} ms")
            detail = {"input": s.get("input"), "output": s.get("output")}
            if s.get("error"):
                detail["error"] = s["error"]
            st.code(json.dumps(detail, ensure_ascii=False, indent=1, default=str)[:1500], language="json")


def plan_view(result: dict[str, Any]) -> None:
    """Prediction, plan, timeline, similar games and sources of an agent result or a saved plan."""
    if result.get("prediction"):
        prediction_summary(result["prediction"])
        factor_chart(result["prediction"])
    plan = result.get("plan")
    if plan:
        st.subheader(plan["headline"])
        st.markdown(md(plan["summary"]))
        sources = {s["number"]: s for s in result.get("sources") or []}
        for i, a in enumerate(plan["actions"], 1):
            refs = " ".join(f"[[{n}]]({sources[n]['url']})" for n in a["sources"] if n in sources)
            st.markdown(md(f"**{i}. {a['title']}** {refs}\n\n{a['what_to_do']}\n\n_Why: {a['why']}_"))
    if result.get("milestones"):
        st.markdown("**Timeline**")
        st.dataframe(pd.DataFrame(result["milestones"])[["date", "title", "detail"]], hide_index=True,
                     use_container_width=True)
    games = result.get("similar_games")
    if games:
        st.markdown("**Comparable successful games** (same segment, released 2018 or later)")
        st.dataframe(pd.DataFrame(games)[["name", "release_year", "price", "languages", "reviews", "positive_ratio",
                                          "steam_url"]],
                     column_config={"steam_url": st.column_config.LinkColumn("Steam page"),
                                    "positive_ratio": st.column_config.NumberColumn("positive", format="percent"),
                                    "price": st.column_config.NumberColumn(format="$%.2f")},
                     hide_index=True, use_container_width=True)
    if result.get("sources"):
        with st.expander("Steamworks sources"):
            for s in result["sources"]:
                st.markdown(f"[{s['number']}] [{s['title']} › {s['section']}]({s['url']})")


def plan_downloads(plan_id: str, key: str) -> None:
    c1, c2 = st.columns(2)
    try:
        c1.download_button("📅 Calendar (.ics)", api.plan_file(plan_id, "calendar.ics"),
                           file_name=f"launch_plan_{plan_id}.ics", mime="text/calendar", key=f"ics-{key}")
        c2.download_button("📄 PDF report", api.plan_file(plan_id, "report.pdf"),
                           file_name=f"launch_plan_{plan_id}.pdf", mime="application/pdf", key=f"pdf-{key}")
    except api.APIError as exc:
        show_error(exc)
