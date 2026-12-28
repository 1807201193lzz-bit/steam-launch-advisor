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


STEPS = {"understand": "Understand the request", "check_info": "Check game details",
         "predict": "Run the model and calculate SHAP factors", "research": "Search Steamworks",
         "draft_plan": "Prepare the launch strategy", "answer_docs": "Check documentation",
         "ask_user": "Identify missing details", "small_talk": "Prepare reply"}


def send(message: str, game: dict | None = None) -> None:
    state.chat.append({"role": "user", "text": message})
    with st.status("Working on your request…", expanded=True) as progress:
        try:
            for event in api.agent_events(message, state.thread_id, game):
                if event["type"] == "result":
                    result = event["result"]
                    break
                label = STEPS.get(event["node"], event["node"])
                marker = "⚠" if event["warning"] else "✓"
                st.write(f"{marker} {label} · {event['seconds']:.1f}s elapsed")
                next_step = {"check_info": "Checking the proposal…", "predict": "Searching Steamworks…",
                             "research": "Drafting the plan…"}
                if event["node"] in next_step and not event["warning"]:
                    progress.update(label=next_step[event["node"]])
            progress.update(label="Response ready", state="complete")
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
            ui.show_error(exc)
            st.stop()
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
    st.rerun()

if not state.chat:
    ui.hero("Steam launch advisor", "Turn your game idea", "into a launch plan.",
            "Share your genre, price and release date. Get a forecast and a plan you can review before saving.")
    with st.container(key="launch_prompt"):
        if first := st.chat_input("Try a $14.99 adventure game launching next June on Windows…", key="first"):
            send(first)
            st.rerun()
    st.caption("Requests and predictions are logged. A launch plan is saved only after approval.")
    ui.section_label("Try an example")
    with st.container(key="examples"):
        cols = st.columns(len(EXAMPLES))
        for i, (col, (title, text)) in enumerate(zip(cols, EXAMPLES)):
            if col.button(f"**{title}**\n\n{ui.md(text)}\n\nRun this example →", key=f"ex{i}", use_container_width=True):
                send(text)
                st.rerun()

    ui.kpi_row([ui.kpi("db", "Games analysed", "90,144", "58,999 used to train the model"),
                ui.kpi("chart", "PR-AUC lift", "4.4×", "2024 test vs. chance"),
                ui.kpi("book", "Doc passages", "572", "50 Steamworks pages"),
                ui.kpi("check", "Answers with citations", "17 / 17", "Answerable test cases · v1.0.0")])
    ui.section_label("How the agent works")
    ui.how_it_works()

if state.chat:
    current = state.chat[-1].get("result") or {}
    title, subtitle = {
        "awaiting_confirmation": ("Your launch plan", "Review the strategy and supporting evidence before saving."),
        "saved": ("Plan saved", "Download your report and calendar below."),
        "needs_info": ("Game details", "Complete your proposal in the chat below."),
        "rejected": ("Revise your plan", "Tell the advisor what to change."),
        "answered": ("Steamworks guidance" if current.get("sources") else "Advisor response",
                     "Ask a follow-up question or describe your game."),
    }.get(current.get("status"), ("Launch advisor", "Review the message below."))
    ui.page_header("Launch agent", title, subtitle, glyph="bot")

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
elif state.chat and (prompt := st.chat_input("Describe your game: genre, price, languages, platforms, release date…")):
    send(prompt)
    st.rerun()
