"""Game evaluation form: calls the prediction endpoint directly (no LLM)."""
from datetime import date, timedelta

import streamlit as st

import api
import ui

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

with st.form("game", border=False):
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.section_label("Game and price")
            genres = st.multiselect("Genres", opts["genres"] + opts["software_genres"], default=["Indie"])
            categories = st.multiselect("Steam features", opts["categories"], default=["Single-player"])
            c1, c2 = st.columns(2)
            price = c1.number_input("Price (USD, 0 = free)", 0.0, 500.0, 14.99, step=1.0)
            release = c2.date_input("Planned release date", date.today() + timedelta(days=180))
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
    submitted = st.form_submit_button("Estimate success", type="primary", icon=":material/query_stats:")

if submitted:
    game = {"price": price, "release_date": release.isoformat(), "genres": genres, "categories": categories,
            "languages": languages, "audio_languages": audio, "windows": windows, "mac": mac, "linux": linux,
            "achievements": achievements, "screenshots": screenshots, "description_length": description,
            "required_age": required_age, "mature_content": mature, "uses_ai": uses_ai,
            "developer_prior_games": dev_prior, "publisher_prior_games": pub_prior, "self_published": self_published}
    with st.spinner("Scoring the game…"):
        try:
            st.session_state.last_prediction = api.predict(game)
        except api.APIError as exc:
            ui.show_error(exc)

if pred := st.session_state.get("last_prediction"):
    ui.section_label("Result")
    ui.prediction_view(pred)
