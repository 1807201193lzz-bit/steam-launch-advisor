"""Success prediction with explanations.

The saved model (models/success_model.joblib) is the notebook's calibrated LightGBM:
    CalibratedClassifierCV( FrozenEstimator( Pipeline[prep -> LGBMClassifier] ), method="isotonic" )
The probability comes from the calibrated model, so it can be read as a real chance
("about 30 of 100 similar games succeeded").

Explanations are SHAP values. LightGBM computes exact TreeSHAP values itself (`pred_contrib=True`),
which gives the same numbers as shap.TreeExplainer without shipping the shap package in the Docker image.
They explain the uncalibrated model's score in log-odds: a positive value pushes the prediction towards
success and a negative value pushes it away. Calibration is monotonic, so the direction and ranking of the
factors also hold for the calibrated probability.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.ml.features import MODELS_DIR, FeatureConfig, build_feature_row, segment_vector, slug

# Human-readable names for the engineered features
BASE_LABELS = {
    "log_price": "Price (USD)", "is_free": "Free to play", "release_month": "Release month",
    "release_weekday": "Release weekday (0 = Monday)", "is_q4_release": "Released in Q4 (Oct-Dec)",
    "is_weekend_release": "Released on a weekend", "required_age": "Required age",
    "mature_content": "Mature content descriptors", "uses_ai": "Discloses AI-generated content",
    "windows": "Windows support", "mac": "macOS support", "linux": "Linux support",
    "n_platforms": "Number of platforms", "n_languages": "Number of interface/subtitle languages",
    "n_audio_languages": "Number of full-audio languages", "achievements": "Number of achievements",
    "n_screenshots": "Number of screenshots", "log_about_length": "Store description length (characters)",
    "n_genres": "Number of genres", "is_software": "Is software (not a game)",
    "n_categories": "Number of Steam features", "dev_prior_games": "Developer's previous Steam releases",
    "pub_prior_games": "Publisher's previous Steam releases", "self_published": "Self-published",
}
# Features shown with their original value instead of the transformed one
RAW_VALUE_OF = {"log_price": "price", "log_about_length": "about_length"}


# One wording for the three bands everywhere (API, chat, PDF, frontend). "risk_level" keeps its API values, but
# "high" means a HIGH chance of success, so the text never says "risk". Boundaries are the model's own numbers:
# p >= decision threshold -> high; 2023 base rate <= p < threshold -> moderate; p < base rate -> low.
OUTLOOK_LABELS = {"high": "at or above the success threshold",
                  "moderate": "at or above the 2023 average, below the success threshold",
                  "low": "below the 2023 average"}
SUCCESS_DEFINITION = "success = at least 100 reviews with at least 70% positive"


@dataclass
class Factor:
    feature: str
    label: str
    value: Any
    impact: float          # SHAP value (log-odds); > 0 raises the success chance, < 0 lowers it

    def as_dict(self) -> dict[str, Any]:
        return {"feature": self.feature, "label": self.label, "value": self.value, "impact": round(self.impact, 4)}


@dataclass
class Prediction:
    probability: float
    risk_level: str
    predicted_success: bool
    segment_id: int
    segment_name: str
    top_positive: list[Factor]
    top_negative: list[Factor]
    warnings: list[str]


class SuccessPredictor:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.cfg = FeatureConfig.load(models_dir / "feature_config.json")
        self.meta = json.loads((models_dir / "model_meta.json").read_text(encoding="utf-8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = joblib.load(models_dir / "success_model.joblib")
            self.segmenter = joblib.load(models_dir / "segment_kmeans.joblib")
        pipeline = self.model.calibrated_classifiers_[0].estimator.estimator   # FrozenEstimator -> Pipeline
        self.prep = pipeline.named_steps["prep"]
        self.booster = pipeline.named_steps["model"]
        self.input_features: list[str] = self.meta["input_features"]
        self.transformed_names: list[str] = list(self.prep.get_feature_names_out())
        self.threshold: float = self.meta["decision_threshold"]
        self.base_rate: float = self.meta["recent_base_rate"]
        self.labels = {**BASE_LABELS,
                       **{f"lang_{slug(x)}": f"Language: {x}" for x in self.cfg.language_vocab},
                       **{f"genre_{slug(x)}": f"Genre: {x}" for x in self.cfg.genre_vocab},
                       **{f"cat_{slug(x)}": f"Steam feature: {x}" for x in self.cfg.category_vocab}}

    # ------------------------------------------------------------------ features
    def features(self, game: dict[str, Any]) -> pd.DataFrame:
        """One-row DataFrame in the exact column order the model was trained on."""
        row = build_feature_row(game, self.cfg)
        row["segment"] = int(self.segmenter.predict(segment_vector(row, self.cfg))[0])
        return pd.DataFrame([row])[self.input_features]

    def input_warnings(self, game: dict[str, Any]) -> list[str]:
        """Inputs the model has no column for (they still count towards n_genres / n_categories)."""
        notes = []
        known_genres = set(self.cfg.genre_vocab) | self.cfg.software_genres
        unknown = [g for g in game["genres"] if g not in known_genres]
        if unknown:
            notes.append(f"Genres without their own model feature (only counted): {', '.join(unknown)}")
        ignored = [c for c in game["categories"] if c in self.cfg.excluded_categories]
        if ignored:
            notes.append(f"Ignored Steam features (not known at launch, see the leakage analysis): {', '.join(ignored)}")
        return notes

    def outlook(self, p: float) -> str:
        return OUTLOOK_LABELS[self.risk_level(p)]

    def risk_level(self, p: float) -> str:
        if p >= self.threshold:
            return "high"
        return "moderate" if p >= self.base_rate else "low"

    # ------------------------------------------------------------------ prediction + explanation
    def predict_proba(self, game: dict[str, Any]) -> float:
        return float(self.model.predict_proba(self.features(game))[0, 1])

    def explain(self, X: pd.DataFrame, game: dict[str, Any]) -> list[Factor]:
        Xt = pd.DataFrame(self.prep.transform(X), columns=self.transformed_names)
        contrib = self.booster.predict(Xt, pred_contrib=True)[0]          # last value = base value
        values = dict(zip(self.transformed_names, contrib[:-1]))
        segment = int(X["segment"].iloc[0])
        factors = [Factor("segment", "Market segment", self.cfg.segment_names[segment],
                          float(sum(v for k, v in values.items() if k.startswith("segment_"))))]
        row = X.iloc[0]
        for name, impact in values.items():
            if name.startswith("segment_") or abs(impact) < 1e-6:
                continue
            raw_key = RAW_VALUE_OF.get(name)
            value = game[raw_key] if raw_key else row[name].item()
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            factors.append(Factor(name, self.labels.get(name, name), value, float(impact)))
        return factors

    def predict(self, game: dict[str, Any], top_k: int = 5) -> Prediction:
        X = self.features(game)
        p = float(self.model.predict_proba(X)[0, 1])
        factors = self.explain(X, game)
        positive = sorted((f for f in factors if f.impact > 0), key=lambda f: -f.impact)[:top_k]
        negative = sorted((f for f in factors if f.impact < 0), key=lambda f: f.impact)[:top_k]
        segment = int(X["segment"].iloc[0])
        return Prediction(probability=p, risk_level=self.risk_level(p), predicted_success=p >= self.threshold,
                          segment_id=segment, segment_name=self.cfg.segment_names[segment],
                          top_positive=positive, top_negative=negative, warnings=self.input_warnings(game))

    def predict_payload(self, game: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        """The prediction as a plain dict (the /predict response and the agent's tool output)."""
        r = self.predict(game, top_k)
        return {"success_probability": round(r.probability, 4), "risk_level": r.risk_level,
                "outlook": OUTLOOK_LABELS[r.risk_level],
                "predicted_success": r.predicted_success, "decision_threshold": self.threshold,
                "recent_base_rate": self.base_rate, "segment": {"id": r.segment_id, "name": r.segment_name},
                "top_positive_factors": [f.as_dict() for f in r.top_positive],
                "top_negative_factors": [f.as_dict() for f in r.top_negative],
                "warnings": r.warnings, "model_version": self.meta["version"]}

    def model_info(self) -> dict[str, Any]:
        keys = ("model_name", "version", "trained_on", "target", "decision_threshold", "recent_base_rate",
                "risk_bands", "metrics")
        return {k: self.meta[k] for k in keys}
