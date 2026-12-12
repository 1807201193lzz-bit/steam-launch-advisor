"""find_similar_games: recent successful games closest to the user's game.

Candidates are successful games (2018+) from the same market segment (the notebook's K-means cluster).
Within the segment, games are ranked by distance on genre and Steam-feature flags plus price and
number of languages. This gives the developer concrete, comparable examples to study.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.features import MODELS_DIR


class SimilarGames:
    def __init__(self, path: Path = MODELS_DIR / "reference_games.csv.gz"):
        self.games = pd.read_csv(path)
        self.flag_cols = [c for c in self.games.columns if c.startswith(("genre_", "cat_"))]

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        # price and languages on a log scale so that $10 vs $20 counts more than $50 vs $60
        numeric = np.column_stack([np.log1p(df["price"]) / 2, np.log1p(df["n_languages"]) / 2])
        return np.hstack([df[self.flag_cols].to_numpy(dtype=float), numeric])

    def find(self, features: pd.DataFrame, k: int = 5) -> list[dict]:
        """features: the one-row model input built by SuccessPredictor.features()."""
        segment = int(features["segment"].iloc[0])
        pool = self.games[self.games["segment"] == segment]
        if pool.empty:
            pool = self.games
        query = features.assign(price=np.expm1(features["log_price"]))
        dist = np.linalg.norm(self._matrix(pool) - self._matrix(query)[0], axis=1)
        best = pool.assign(distance=dist).sort_values(["distance", "total_reviews"], ascending=[True, False]).head(k)
        return [{"name": r.name, "release_year": int(r.release_year), "price": float(r.price),
                 "languages": int(r.n_languages), "genres": r.genres.split("|"),
                 "reviews": int(r.total_reviews), "positive_ratio": float(r.positive_ratio),
                 "steam_url": f"https://store.steampowered.com/app/{int(r.app_id)}/"}
                for r in best.itertuples()]
