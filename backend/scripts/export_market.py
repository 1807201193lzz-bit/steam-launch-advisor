"""Export aggregate market counts. Run after the notebook with the notebook environment."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
data = pd.read_parquet(ROOT / "data/processed/games_clean.parquet",
                       columns=["release_year", "price", "genres", "n_languages", "success"])
data["price_band"] = pd.cut(data.price, [-0.01, 0, 2.99, 4.99, 9.99, 14.99, 19.99, 29.99, 100],
                            labels=False, right=True)
data["language_band"] = pd.cut(data.n_languages, [-1, 1, 2, 4, 9, 14, float("inf")], labels=False)
# An all-market row counts each release once, even when its genres overlap.
data["genre"] = data.genres.map(lambda genres: ["All genres", *sorted(set(genres))])
rows = data.explode("genre")
out = rows.groupby(["release_year", "genre", "price_band", "language_band"], as_index=False).agg(
    games=("success", "size"), hits=("success", "sum"))
all_games = out.loc[out.genre == "All genres"]
assert all_games.games.sum() == len(data) and all_games.hits.sum() == data.success.sum()
out.to_csv(ROOT / "frontend/views/market.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
