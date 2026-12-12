"""Game evaluation form: calls the prediction endpoint directly (no LLM)."""
from datetime import date, timedelta

import streamlit as st

import api
import ui

st.title("🎯 Evaluate a game")
st.caption("The trained model estimates the chance that the game reaches at least 100 reviews with 70% or more "
           "positive, and explains which properties drive the estimate.")


@st.cache_data(ttl=600, show_spinner=False)
def load_options():
    return api.options()


try:
    opts = load_options()
except api.APIError as exc:
    ui.show_error(exc)
    st.stop()

with st.form("game"):
    c1, c2 = st.columns(2)
    genres = c1.multiselect("Genres", opts["genres"] + opts["software_genres"], default=["Indie"])
    categories = c2.multiselect("Steam features", opts["categories"], default=["Single-player"])
    c1, c2, c3 = st.columns(3)
    price = c1.number_input("Price (USD, 0 = free)", 0.0, 500.0, 14.99, step=1.0)
    release = c2.date_input("Planned release date", date.today() + timedelta(days=180))
    achievements = c3.number_input("Achievements", 0, 10000, 20)
    c1, c2 = st.columns(2)
    languages = c1.multiselect("Interface / subtitle languages", opts["languages"], default=["English"],
                               accept_new_options=True)
    audio = c2.multiselect("Full-audio languages", opts["languages"], default=[], accept_new_options=True)
    c1, c2, c3 = st.columns(3)
    windows = c1.checkbox("Windows", True)
    mac = c2.checkbox("macOS")
    linux = c3.checkbox("Linux")
    c1, c2, c3 = st.columns(3)
    screenshots = c1.number_input("Screenshots", 0, 200, 8)
    description = c2.number_input("Store description length (characters)", 0, 100000, 1500, step=100)
    required_age = c3.number_input("Required age", 0, 21, 0)
    c1, c2, c3 = st.columns(3)
    dev_prior = c1.number_input("Developer's previous Steam games", 0, 1000, 0)
    pub_prior = c2.number_input("Publisher's previous Steam games", 0, 10000, 0)
    self_published = c3.checkbox("Self-published", True)
    c1, c2 = st.columns(2)
    mature = c1.checkbox("Mature content descriptors")
    uses_ai = c2.checkbox("Discloses AI-generated content")
    submitted = st.form_submit_button("Estimate success", type="primary")

if submitted:
    game = {"price": price, "release_date": release.isoformat(), "genres": genres, "categories": categories,
            "languages": languages, "audio_languages": audio, "windows": windows, "mac": mac, "linux": linux,
            "achievements": achievements, "screenshots": screenshots, "description_length": description,
            "required_age": required_age, "mature_content": mature, "uses_ai": uses_ai,
            "developer_prior_games": dev_prior, "publisher_prior_games": pub_prior, "self_published": self_published}
    try:
        st.session_state.last_prediction = api.predict(game)
    except api.APIError as exc:
        ui.show_error(exc)

if pred := st.session_state.get("last_prediction"):
    st.divider()
    ui.prediction_summary(pred)
    ui.factor_chart(pred)
