"""Historical market explorer. The bundled counts are aggregated before deployment."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import ui

PRICES = ["Free", "Under 3", "3–4.99", "5–9.99", "10–14.99", "15–19.99", "20–29.99", "30–100"]
LANGS = ["0–1", "2", "3–4", "5–9", "10–14", "15+"]


@st.cache_data(show_spinner=False)
def counts():
    return pd.read_csv(Path(__file__).with_name("market.csv.gz"))


def series(df, field):
    out = df.groupby(field, as_index=False)[["games", "hits"]].sum()
    out["rate"] = out.hits / out.games
    if field == "genre":
        out = out.nlargest(10, "games")
    labels = {"price_band": PRICES, "language_band": LANGS}
    out["group"] = out[field].map(labels[field].__getitem__) if field in labels else out[field].astype(str)
    return out


def plot(df, field, title, volume=False):
    grouped = series(df, field)
    with st.container(border=True):
        ui.section_label(title)
        if grouped.empty:
            st.caption("No matching releases.")
            return
        color = ui.CYAN if volume else "#207a76"
        metric = alt.X("games:Q", title="Releases", axis=alt.Axis(format=",d", tickCount=4)) if volume else alt.X(
            "rate:Q", title="Share meeting the target", axis=alt.Axis(format=".0%", tickCount=5))
        chart = alt.Chart(grouped).mark_bar(cornerRadiusEnd=4, height=14, color=color).encode(
            y=alt.Y("group:N", title=None, sort=grouped.group.tolist(), axis=alt.Axis(labelLimit=145)),
            x=metric, tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("games:Q", title="Releases", format=","),
                               alt.Tooltip("hits:Q", title="Met target", format=","),
                               alt.Tooltip("rate:Q", title="Share", format=".1%")])
        st.altair_chart(chart.properties(height=max(150, 26 * len(grouped))), width="stretch")
        if (grouped.games < 30).any():
            st.caption("Some groups have fewer than 30 releases. Treat their rates cautiously.")


ui.page_header("Steam catalogue", "Market insights",
               "Explore the share of games with at least 100 reviews and 70% positive feedback. "
               "Older games have had more time to collect reviews.", glyph="chart")
data = counts()
a, b, c = st.columns([1.2, 1, 1])
genre = a.selectbox("Genre", ["All genres"] + sorted(set(data.genre) - {"All genres"}))
years = b.slider("Release years", 2014, 2024, (2014, 2024))
price = c.selectbox("Price in USD", ["All prices", *PRICES])
filtered = data[data.release_year.between(*years)]
if price != "All prices":
    filtered = filtered[filtered.price_band == PRICES.index(price)]
sample = filtered[filtered.genre == genre]
n, hits = int(sample.games.sum()), int(sample.hits.sum())
if not n:
    st.info("No releases match this selection. Widen the years or change the price range.")
    st.stop()
overall = filtered[filtered.genre == "All genres"]
baseline = overall.hits.sum() / overall.games.sum()
ui.kpi_row([ui.kpi("db", "Releases", f"{n:,}", ui.esc(genre)),
            ui.kpi("flag", "Met target", f"{hits:,}", "Review count and rating"),
            ui.kpi("target", "Target rate", f"{hits/n:.1%}", "Selected sample"),
            ui.kpi("layers", "All genres", f"{baseline:.1%}", "Same years and price")])
left, right = st.columns(2)
with left:
    plot(sample, "release_year", "Releases per year", True)
    plot(sample, "price_band", "Price in USD")
with right:
    plot(sample, "release_year", "Target rate by year")
    plot(sample, "language_band", "Supported languages")
plot(filtered[filtered.genre != "All genres"], "genre", "Ten largest genres at this price and period")
st.caption("The genre comparison keeps all genres for context. A game can appear in multiple genres. "
           "All-genre totals count each game once. These are historical associations, not sales forecasts.")
with st.expander("Annual figures and data source"):
    st.dataframe(series(sample, "release_year")[["release_year", "games", "hits", "rate"]],
                 hide_index=True, column_config={"rate": st.column_config.NumberColumn(format="percent")})
    st.markdown("[Fronkon Games Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) · "
                "Cleaned 2014–2024 cohort from the project notebook.")
