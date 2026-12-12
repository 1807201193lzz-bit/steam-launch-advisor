"""Agent chat: the agent evaluates the game, researches the rules, drafts a plan and waits for approval."""
import streamlit as st

import api
import ui

EXAMPLES = [
    "I'm making a pixel-art roguelike deckbuilder called Card Crawler. English only, Windows only.",
    "Cozy farming sim for $14.99, releasing March 2027 on Windows and Mac, in English, German, "
    "Simplified Chinese and Japanese, with 40 achievements and Steam Cloud.",
    "What are the rules for screenshots on my store page?",
]

st.title("🧭 Launch advisor agent")
st.caption("Describe your game. The agent estimates its chance of success, looks up the relevant Steamworks "
           "rules for its weak points and drafts a launch plan. Nothing is saved until you confirm.")

state = st.session_state
state.setdefault("thread_id", None)
state.setdefault("chat", [])

with st.sidebar:
    if st.button("➕ New conversation", use_container_width=True):
        state.thread_id, state.chat = None, []
        st.rerun()


def send(message: str) -> None:
    state.chat.append({"role": "user", "text": message})
    with st.spinner("The agent is working (prediction, documentation search, planning)…"):
        try:
            result = api.agent_chat(message, state.thread_id)
        except api.APIError as exc:
            state.chat.append({"role": "assistant", "text": f"⚠️ {exc}", "result": None})
            return
    state.thread_id = result["thread_id"]
    state.chat.append({"role": "assistant", "text": result["reply"], "result": result})


def confirm(approve: bool) -> None:
    with st.spinner("Saving the plan, creating the calendar and the PDF…" if approve else "Discarding the plan…"):
        try:
            result = api.agent_confirm(state.thread_id, approve)
        except api.APIError as exc:
            state.chat.append({"role": "assistant", "text": f"⚠️ {exc}", "result": None})
            return
    state.chat.append({"role": "user", "text": "✅ Approved" if approve else "❌ Rejected"})
    state.chat.append({"role": "assistant", "text": result["reply"], "result": result})


if not state.chat:
    st.markdown("**Try an example:**")
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"ex{i}"):
            send(example)
            st.rerun()

for i, msg in enumerate(state.chat):
    with st.chat_message(msg["role"]):
        result = msg.get("result")
        if result and result.get("status") == "awaiting_confirmation":
            ui.plan_view(result)        # rich view instead of the plain-text plan
        else:
            st.markdown(ui.md(msg["text"]))
        if result:
            if result.get("status") == "saved" and result.get("plan_id"):
                ui.plan_downloads(result["plan_id"], key=str(i))
            ui.trace_view(result.get("trace", []))

last = state.chat[-1].get("result") if state.chat else None
if last and last.get("status") == "awaiting_confirmation":
    st.info("Save this plan to the database and create the calendar (.ics) and the PDF report?", icon="✋")
    c1, c2 = st.columns(2)
    if c1.button("✅ Confirm and save", type="primary", use_container_width=True):
        confirm(True)
        st.rerun()
    if c2.button("❌ Reject", use_container_width=True):
        confirm(False)
        st.rerun()
elif prompt := st.chat_input("Describe your game or ask about Steam's rules"):
    send(prompt)
    st.rerun()
