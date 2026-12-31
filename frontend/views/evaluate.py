"""Game evaluation form and strategy simulation: both call the prediction endpoint directly (no LLM)."""
import json
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

import api
import ui

_calendar = st.components.v2.component(
    "release_calendar", js=Path(__file__).with_name("calendar.js").read_text(encoding="utf-8")
)


def release_date(label: str, key: str) -> date:
    """Keep one Python date per scenario, including on copy and reset."""
    state = st.session_state
    tomorrow = date.today() + timedelta(days=1)
    limit = date(tomorrow.year + 10, 12, 31)
    current = state.get(key, date.today() + timedelta(days=180))
    if not tomorrow <= current <= limit:
        current = tomorrow
    result = _calendar(key=f"picker_{key}", on_pick_change=lambda: None,
                       data=dict(label=label, value=current.isoformat(),
                                 min=tomorrow.isoformat(), max=limit.isoformat()))
    if result.pick:
        try:
            chosen = date.fromisoformat(result.pick)
        except (TypeError, ValueError):
            chosen = None
        if chosen and tomorrow <= chosen <= limit:
            current = chosen
    state[key] = current
    return current

ui.page_header("Prediction model", "Evaluate a game", glyph="chart", subtitle=
               "Enter what you know before launch. The trained model estimates the chance that the game reaches at "
               "least 100 reviews with 70% or more positive, and shows which properties drive the estimate. "
               "No language model is involved.")


@st.cache_data(ttl=600, show_spinner=False)
def load_options():
    return api.options()


try:
    opts = load_options()
except api.APIError as exc:
    ui.show_error(exc)
    st.stop()

with st.container(key="base_game_editor"):
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.section_label("Game and price")
            genres = st.multiselect("Genres", opts["genres"] + opts["software_genres"], default=["Indie"])
            categories = st.multiselect("Steam features", opts["categories"], default=["Single-player"])
            c1, c2 = st.columns(2)
            price = c1.number_input("Price (USD, 0 = free)", 0.0, 500.0, 14.99, step=1.0)
            with c2:
                release = release_date("Planned release date", "base_release_date")
            c1, c2 = st.columns(2)
            required_age = c1.number_input("Required age", 0, 21, 0)
            with c2:
                mature = st.checkbox("Mature content")
                uses_ai = st.checkbox("AI-generated content")
        with st.container(border=True):
            ui.section_label("Team")
            c1, c2 = st.columns(2)
            dev_prior = c1.number_input("Developer releases", 0, 1000, 0, help="Steam games the developer released before this one")
            pub_prior = c2.number_input("Publisher releases", 0, 10000, 0, help="Steam games the publisher released before this one")
            self_published = st.checkbox("Self-published", True)
    with right:
        with st.container(border=True):
            ui.section_label("Languages and platforms")
            languages = st.multiselect("Interface / subtitle languages", opts["languages"], default=["English"],
                                       accept_new_options=True)
            audio = st.multiselect("Full-audio languages", opts["languages"], default=[], accept_new_options=True)
            c1, c2, c3 = st.columns(3)
            windows = c1.checkbox("Windows", True)
            mac = c2.checkbox("macOS")
            linux = c3.checkbox("Linux")
        with st.container(border=True):
            ui.section_label("Store page")
            c1, c2, c3 = st.columns(3)
            achievements = c1.number_input("Achievements", 0, 10000, 20)
            screenshots = c2.number_input("Screenshots", 0, 200, 8)
            description = c3.number_input("Description", 0, 100000, 1500, step=100,
                                          help="Length of the store description in characters")
    submitted = st.button("Estimate success", type="primary", icon=":material/query_stats:")

game = {"price": price, "release_date": release.isoformat(), "genres": genres, "categories": categories,
        "languages": languages, "audio_languages": audio, "windows": windows, "mac": mac, "linux": linux,
        "achievements": achievements, "screenshots": screenshots, "description_length": description,
        "required_age": required_age, "mature_content": mature, "uses_ai": uses_ai,
        "developer_prior_games": dev_prior, "publisher_prior_games": pub_prior, "self_published": self_published}

state = st.session_state
if submitted:
    state.last_prediction = state.sim_results = None
    with st.spinner("Scoring the game…"):
        try:
            st.session_state.last_prediction = api.predict(game)
            st.session_state.base_game = game
        except api.APIError as exc:
            ui.show_error(exc)

if state.get("last_prediction") and state.get("base_game") != game:
    state.last_prediction = state.sim_results = None
    state.sim_base = None
    st.info("Game details changed. Estimate again to update your baseline and scenarios.")
pred, base = state.get("last_prediction"), state.get("base_game")
if pred:
    ui.section_label("Result")
    ui.prediction_view(pred)

# ---------------------------------------------------------------- strategy simulation
# Copy the evaluated game into scenarios A and B, change a few launch decisions, and score all of them with the
# same /predict endpoint. Differences are in percentage points; the model reflects historical associations only.
SIM_FIELDS = {"price": "Price (USD)", "release_date": "Release date", "languages": "Interface languages",
              "platforms": "Platforms", "categories": "Steam features", "achievements": "Achievements",
              "screenshots": "Screenshots"}
SCENARIOS = ("A", "B")


def shown(game: dict, field: str) -> str:
    if field == "price":
        return "Free" if game["price"] == 0 else f"${game['price']:.2f}"
    if field == "platforms":
        return ", ".join(n for n, k in (("Windows", "windows"), ("macOS", "mac"), ("Linux", "linux"))
                         if game.get(k)) or "none"
    value = game.get(field)
    return ", ".join(value) or "none" if isinstance(value, list) else str(value)


def load_scenario(name: str, game: dict) -> None:
    for key in ("price", "languages", "categories", "achievements", "screenshots", "windows", "mac", "linux"):
        state[f"{name}_{key}"] = list(game[key]) if isinstance(game[key], list) else game[key]
    state[f"{name}_release_date"] = date.fromisoformat(game["release_date"])


def read_scenario(name: str, base_game: dict) -> dict:
    game = dict(base_game)
    for key in ("price", "languages", "categories", "achievements", "screenshots", "windows", "mac", "linux"):
        game[key] = state[f"{name}_{key}"]
    game["release_date"] = state[f"{name}_release_date"].isoformat()
    return game


def changed(game: dict, other: dict) -> list[str]:
    return [f for f in SIM_FIELDS if shown(game, f) != shown(other, f)]


def scenario_editor(name: str) -> None:
    with st.container(border=True):
        ui.section_label(f"Scenario {name}")
        c1, c2 = st.columns(2)
        c1.number_input("Price (USD, 0 = free)", 0.0, 500.0, step=1.0, key=f"{name}_price")
        with c2:
            release_date("Release date", f"{name}_release_date")
        st.multiselect("Interface / subtitle languages", opts["languages"], key=f"{name}_languages",
                       accept_new_options=True)
        c1, c2, c3 = st.columns(3)
        c1.checkbox("Windows", key=f"{name}_windows")
        c2.checkbox("macOS", key=f"{name}_mac")
        c3.checkbox("Linux", key=f"{name}_linux")
        st.multiselect("Steam features", opts["categories"], key=f"{name}_categories")
        c1, c2 = st.columns(2)
        c1.number_input("Achievements", 0, 10000, key=f"{name}_achievements")
        c2.number_input("Screenshots", 0, 200, key=f"{name}_screenshots")


def delta(points: float) -> str:
    if abs(points) < 0.05:
        return "<span class='sla-muted'>±0.0 pts</span>"
    cls, arrow = ("sla-up", "▲") if points > 0 else ("sla-down", "▼")
    return f"<span class='{cls}'>{arrow} {points:+.1f} pts</span>"


if pred and base:
    base_id = json.dumps(base, sort_keys=True)
    if state.get("sim_base") != base_id or "A_price" not in state:              # a new evaluation: both scenarios start from it again
        for name in SCENARIOS:
            load_scenario(name, base)
        state.sim_base, state.sim_results, state.comparison_stale = base_id, None, False

    ui.section_label("Compare launch strategies")
    st.caption("Scenarios A and B start as copies of the game above. Change one group of decisions in each "
               "(for example the price in A, then languages in B) and compare. Every scenario is scored by the same "
               "/predict endpoint; no language model is used.")
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        scenario_editor("A")
    with col_b:
        scenario_editor("B")
    c1, c2, c3 = st.columns(3)

    def reset_scenarios():
        for name in SCENARIOS:
            load_scenario(name, base)
        state.sim_results = None
        state.comparison_stale = False

    c3.button("Reset scenarios", icon=":material/restart_alt:", on_click=reset_scenarios, use_container_width=True)
    current = {"Original": base, **{f"Scenario {n}": read_scenario(n, base) for n in SCENARIOS}}
    if state.sim_results and state.sim_results["games"] != current:
        state.sim_results = None
        state.comparison_stale = True
    c2.button("Copy A into B", icon=":material/content_copy:", use_container_width=True,
              on_click=lambda: load_scenario("B", read_scenario("A", base)))
    if c1.button("Compare scenarios", type="primary", icon=":material/compare_arrows:", use_container_width=True):
        games = current
        state.sim_results = None
        state.comparison_stale = False
        with st.spinner("Scoring the scenarios…"):
            try:
                state.sim_results = {"games": games, "preds": {"Original": pred, **{
                    label: api.predict(g) for label, g in games.items() if label != "Original"}}}
            except api.APIError as exc:
                ui.show_error(exc)

    if state.get("comparison_stale") and not state.sim_results:
        st.info("Settings changed. Compare again before creating a launch plan.")
    if (res := state.get("sim_results")) and res["games"]["Original"] == base:
        games, preds = res["games"], res["preds"]
        p = {label: preds[label]["success_probability"] * 100 for label in games}
        cards = []
        for label in games:
            if label == "Original":
                detail = "the evaluated game"
            else:
                detail = f"{delta(p[label] - p['Original'])} vs. original"
                if label == "Scenario B":
                    detail += f" · {delta(p[label] - p['Scenario A'])} vs. A"
            cards.append(ui.kpi("chart" if label == "Original" else "layers", ui.esc(label), f"{p[label]:.1f}%",
                                f"{detail}<br>{ui.outlook_label(preds[label]['risk_level'])}"))
        ui.kpi_row(cards)
        ui.comparison_chart(p, pred["recent_base_rate"], pred["decision_threshold"])

        fields = sorted({f for label in games for f in changed(games[label], base)}, key=list(SIM_FIELDS).index)
        if fields:
            rows = [{"Changed field": SIM_FIELDS[f], **{label: shown(games[label], f) for label in games}}
                    for f in fields]
            st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            st.info("Both scenarios are identical to the original, so the difference is 0 points.",
                    icon=":material/info:")
        st.caption("Differences are in percentage points and can be negative. The model reflects historical "
                   "associations in Steam data: it cannot prove that a lower price or more languages will sell "
                   "more copies.")

        c1, c2 = st.columns([2, 1.3], vertical_alignment="bottom")
        best = max(games, key=p.get)                   # preselect the scenario with the highest chance
        choice = c1.radio("Plan the launch for", list(games), horizontal=True, index=list(games).index(best))
        if c2.button("Create a launch plan with the agent", icon=":material/smart_toy:", use_container_width=True):
            state.agent_preset = {"label": choice, "game": games[choice]}
            st.switch_page("views/agent.py")
