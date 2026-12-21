"""Agent chat: the agent evaluates the game, researches the rules, drafts a plan and waits for approval."""
import streamlit as st

import api
import ui

EXAMPLES = [
    ("Roguelike deckbuilder",
     "My first game is a pixel-art roguelike deckbuilder (Indie, Strategy). Price $19.99, English only, Windows "
     "only, self-published, 12 achievements, 6 screenshots, planned release 15 October 2027."),
    ("Cozy farming sim",
     "Cozy farming sim for $14.99, releasing March 2027 on Windows and Mac, in English, German, Simplified Chinese "
     "and Japanese, with 40 achievements and Steam Cloud."),
    ("Ask a rule",
     "How long must my Coming Soon page be live before release?"),
]
AVATARS = {"user": ":material/person:", "assistant": ":material/smart_toy:"}

state = st.session_state
state.setdefault("thread_id", None)
state.setdefault("chat", [])

with st.sidebar:
    st.write("")
    if st.button("New conversation", icon=":material/add_comment:", use_container_width=True):
        state.thread_id, state.chat = None, []
        st.rerun()


def send(message: str, game: dict | None = None) -> None:
    state.chat.append({"role": "user", "text": message})
    with st.spinner("The agent is working: prediction, documentation search, planning…"):
        try:
            result = api.agent_chat(message, state.thread_id, game=game)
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
    state.chat.append({"role": "user", "text": "Approved: save the plan" if approve else "Rejected"})
    state.chat.append({"role": "assistant", "text": result["reply"], "result": result})


def scenario_message(label: str, game: dict) -> str:
    price = "free" if game["price"] == 0 else f"${game['price']:.2f}"
    platforms = ", ".join(n for n, k in (("Windows", "windows"), ("macOS", "mac"), ("Linux", "linux")) if game[k])
    return (f"Plan the launch for **{label}** from the strategy simulation: {', '.join(game['genres'])}, {price}, "
            f"release {game['release_date']}, languages {', '.join(game['languages']) or 'none'}, {platforms}, "
            f"{game['achievements']} achievements, {game['screenshots']} screenshots.")


# A scenario chosen on the Evaluate page: start a new conversation with exactly those game details.
if preset := state.pop("agent_preset", None):
    state.thread_id, state.chat = None, []
    send(scenario_message(preset["label"], preset["game"]), game=preset["game"])

if not state.chat:
    ui.hero("Model + Steamworks docs + your approval", "Turn your game idea", "into a launch plan.",
            "Describe your game in a sentence or two. The agent estimates its chance of success, looks up the "
            "Steamworks rules for its weak points and drafts a cited launch plan. Nothing is saved until you "
            "approve it.")
    ui.kpi_row([ui.kpi("db", "Training games", "90,144", "Steam releases 2014–2024"),
                ui.kpi("chart", "PR-AUC vs. chance", "4.4×", "<span class='sla-up'>▲</span> better than chance"),
                ui.kpi("book", "Doc passages", "572", "searchable passages from 50 pages"),
                ui.kpi("check", "Cited answers", "17 / 17", "faithfulness 1.00 in evaluation")])
    ui.section_label("How the agent works")
    ui.how_it_works()
    ui.section_label("Try an example")
    with st.container(key="examples"):
        cols = st.columns(len(EXAMPLES))
        for i, (col, (title, text)) in enumerate(zip(cols, EXAMPLES)):
            if col.button(f"**{title}**\n\n{ui.md(text)}\n\nRun this example →", key=f"ex{i}", use_container_width=True):
                send(text)
                st.rerun()

if state.chat:
    ui.page_header("Launch agent", "Your launch plan", "Answer the agent's questions in the chat; approve the "
                   "plan at the end to save it with a PDF and a calendar file.", glyph="bot")

for i, msg in enumerate(state.chat):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        result = msg.get("result")
        if result and result.get("status") == "awaiting_confirmation":
            ui.plan_view(result)        # rich view instead of the plain-text plan
        elif result and result.get("status") == "saved":
            st.success(ui.md(msg["text"].split(". Calendar:")[0] + "."), icon=":material/check_circle:")
        elif msg["role"] == "user":
            with st.container(key=f"umsg{i}"):
                st.markdown(ui.md(msg["text"]))
        else:
            st.markdown(ui.md(msg["text"]))
        if result:
            if result.get("status") == "saved" and result.get("plan_id"):
                ui.plan_downloads(result["plan_id"], key=str(i))
            ui.trace_view(result.get("trace", []))

last = state.chat[-1].get("result") if state.chat else None
if last and last.get("status") == "awaiting_confirmation":
    with st.container(key="confirm"):
        st.markdown("**Save this launch plan?** It is written to the database, and a PDF report and a calendar "
                    "file (.ics) with the milestones are created.")
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button("Approve and save", icon=":material/check:", type="primary", use_container_width=True):
            confirm(True)
            st.rerun()
        if c2.button("Reject", icon=":material/close:", use_container_width=True):
            confirm(False)
            st.rerun()
elif prompt := st.chat_input("Describe your game: genre, price, languages, platforms, release date…"):
    send(prompt)
    st.rerun()
