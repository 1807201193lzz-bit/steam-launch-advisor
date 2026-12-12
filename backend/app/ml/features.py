"""Turn one game description into the model's input row.

This is a port of the notebook's `build_features` (Part 2) and segment assignment. It must produce
exactly the same columns and values as the notebook did for the training data; otherwise the model sees
different inputs in production than during training (training/serving skew). `tests/test_features_parity.py`
checks this against the notebook's saved feature table.

The vocabularies (which genres, categories and languages become columns) are read from
models/feature_config.json, which the notebook wrote, so they cannot drift apart.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# Raw fields a game needs (same names as the notebook's cleaned table `games_clean.parquet`).
RAW_FIELDS = ["price", "release_month", "release_weekday", "required_age", "mature_content", "uses_ai",
              "windows", "mac", "linux", "languages", "audio_languages", "achievements", "n_screenshots",
              "about_length", "genres", "categories", "dev_prior_games", "pub_prior_games", "self_published"]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@dataclass(frozen=True)
class FeatureConfig:
    genre_vocab: list[str]
    category_vocab: list[str]
    language_vocab: list[str]
    software_genres: set[str]
    excluded_categories: dict[str, str]
    segment_features: list[str]
    segment_names: dict[int, str]
    feature_columns: list[str]

    @classmethod
    def load(cls, path: Path = MODELS_DIR / "feature_config.json") -> "FeatureConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(genre_vocab=raw["genre_vocab"], category_vocab=raw["category_vocab"],
                   language_vocab=raw["language_vocab"], software_genres=set(raw["software_genres"]),
                   excluded_categories=raw["excluded_categories"], segment_features=raw["segment_features"],
                   segment_names={int(k): v for k, v in raw["segment_names"].items()},
                   feature_columns=raw["feature_columns"])


def build_feature_row(game: dict[str, Any], cfg: FeatureConfig) -> dict[str, float]:
    """Same logic as the notebook's build_features, for a single game (without the segment)."""
    languages, genres, categories = list(game["languages"]), list(game["genres"]), list(game["categories"])
    f: dict[str, float] = {}
    f["price"] = float(game["price"])
    f["log_price"] = math.log1p(f["price"])
    f["is_free"] = int(f["price"] == 0)
    f["release_month"] = int(game["release_month"])
    f["release_weekday"] = int(game["release_weekday"])
    f["is_q4_release"] = int(f["release_month"] in (10, 11, 12))
    f["is_weekend_release"] = int(f["release_weekday"] >= 5)
    f["required_age"] = int(game["required_age"])
    f["mature_content"] = int(bool(game["mature_content"]))
    f["uses_ai"] = int(bool(game["uses_ai"]))
    for platform in ("windows", "mac", "linux"):
        f[platform] = int(bool(game[platform]))
    f["n_platforms"] = f["windows"] + f["mac"] + f["linux"]
    f["n_languages"] = len(languages)
    f["n_audio_languages"] = len(game["audio_languages"])
    for lang in cfg.language_vocab:
        f[f"lang_{slug(lang)}"] = int(lang in languages)
    f["achievements"] = int(game["achievements"])
    f["n_screenshots"] = int(game["n_screenshots"])
    f["log_about_length"] = math.log1p(game["about_length"])
    f["n_genres"] = len(genres)
    for genre in cfg.genre_vocab:
        f[f"genre_{slug(genre)}"] = int(genre in genres)
    f["is_software"] = int(any(g in cfg.software_genres for g in genres))
    f["n_categories"] = sum(c not in cfg.excluded_categories for c in categories)
    for cat in cfg.category_vocab:
        f[f"cat_{slug(cat)}"] = int(cat in categories)
    f["dev_prior_games"] = int(game["dev_prior_games"])
    f["pub_prior_games"] = int(game["pub_prior_games"])
    f["self_published"] = int(bool(game["self_published"]))
    return f


def segment_vector(row: dict[str, float], cfg: FeatureConfig) -> np.ndarray:
    """Segment features scaled to unit length, as in the notebook's segment_matrix."""
    x = np.array([[row[c] for c in cfg.segment_features]], dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
