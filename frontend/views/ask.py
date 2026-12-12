"""Steam rules Q&A: RAG over the Steamworks documentation with citations."""
import streamlit as st

import api
import ui

st.title("📚 Ask about Steam's rules")
st.caption("Answers come only from 50 pages of the official Steamworks documentation. Every statement cites its "
           "source; if the documents do not contain the answer, the assistant says so instead of guessing.")

CATEGORIES = {"All documentation": None, "Store page": "store_page", "Pricing & discounts": "pricing",
              "Release process": "release", "Marketing & visibility": "marketing", "Events & Next Fest": "events",
              "Localization": "localization", "Steamworks features": "features", "Policies & rules": "policies"}

with st.form("ask"):
    question = st.text_input("Question", placeholder="How long must my Coming Soon page be live before release?")
    c1, c2 = st.columns([3, 1])
    category = c1.selectbox("Search in", list(CATEGORIES))
    top_k = c2.number_input("Excerpts", 1, 10, 5, help="How many documentation excerpts the answer may use")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    with st.spinner("Searching the documentation…"):
        try:
            st.session_state.last_answer = api.ask(question, CATEGORIES[category], int(top_k))
        except api.APIError as exc:
            ui.show_error(exc)

if answer := st.session_state.get("last_answer"):
    st.divider()
    st.markdown(f"**Q:** {ui.md(answer['question'])}")
    if answer["refused"]:
        st.warning(answer["answer"], icon="🤷")
    else:
        st.markdown(ui.md(answer["answer"]))
    if answer["citations"]:
        st.markdown("**Cited sources**")
        for s in answer["citations"]:
            with st.container(border=True):
                st.markdown(f"**[{s['number']}] [{s['title']} › {s['section']}]({s['url']})** · similarity {s['score']:.2f}")
                st.caption(ui.md(s["excerpt"]) + "…")
    with st.expander(f"All retrieved excerpts ({len(answer['retrieved'])})"):
        for s in answer["retrieved"]:
            st.markdown(f"[{s['number']}] [{s['title']} › {s['section']}]({s['url']}) · {s['score']:.2f}")
