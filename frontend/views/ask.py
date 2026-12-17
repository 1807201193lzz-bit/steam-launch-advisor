"""Steam rules Q&A: RAG over the Steamworks documentation with citations."""
import streamlit as st

import api
import ui

ui.page_header("Documentation search · RAG", "Ask about Steam's rules", glyph="book", subtitle=
               "Answers come only from 50 pages of the official Steamworks documentation. Every statement cites its "
               "source; if the documents do not contain the answer, the assistant says so instead of guessing.")

CATEGORIES = {"All documentation": None, "Store page": "store_page", "Pricing & discounts": "pricing",
              "Release process": "release", "Marketing & visibility": "marketing", "Events & Next Fest": "events",
              "Localization": "localization", "Steamworks features": "features", "Policies & rules": "policies"}
SUGGESTIONS = ["How long must my Coming Soon page be live before release?",
               "How big can a launch discount be?",
               "Can my demo take part in Steam Next Fest?",
               "Which languages does Steam support?"]

state = st.session_state
state.setdefault("ask_q", "")


def pick_suggestion() -> None:
    if state.get("suggestion"):
        state.ask_q, state.run_ask, state.suggestion = state.suggestion, True, None


ui.section_label("Try a question")
st.pills("Try a question", SUGGESTIONS, key="suggestion", on_change=pick_suggestion, label_visibility="collapsed")

with st.form("ask", border=True):
    question = st.text_input("Question", key="ask_q",
                             placeholder="How long must my Coming Soon page be live before release?")
    c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    category = c1.selectbox("Search in", list(CATEGORIES))
    top_k = c2.number_input("Excerpts", 1, 10, 5, help="How many documentation excerpts the answer may use")
    submitted = c3.form_submit_button("Ask", type="primary", icon=":material/search:", use_container_width=True)

if (submitted or state.pop("run_ask", False)) and question.strip():
    with st.spinner("Searching the documentation…"):
        try:
            state.last_answer = api.ask(question, CATEGORIES[category], int(top_k))
        except api.APIError as exc:
            ui.show_error(exc)

if answer := state.get("last_answer"):
    ui.section_label("Answer")
    with st.container(border=True):
        st.markdown(f"#### {ui.md(answer['question'])}")
        if answer["refused"]:
            st.warning(answer["answer"], icon=":material/help:")
        else:
            st.markdown(ui.md(answer["answer"]))
    if answer["citations"]:
        ui.section_label(f"Cited sources ({len(answer['citations'])})")
        cols = st.columns(2)
        for i, s in enumerate(answer["citations"]):
            with cols[i % 2].container(border=True):
                st.markdown(f"**[{s['number']}] [{s['title']} › {s['section']}]({s['url']})**  \n"
                            f":gray[similarity {s['score']:.2f}]")
                st.caption(ui.md(s["excerpt"]) + "…")
    with st.expander(f"All retrieved excerpts ({len(answer['retrieved'])})", icon=":material/list:"):
        for s in answer["retrieved"]:
            st.markdown(f"[{s['number']}] [{s['title']} › {s['section']}]({s['url']}) · :gray[{s['score']:.2f}]")
