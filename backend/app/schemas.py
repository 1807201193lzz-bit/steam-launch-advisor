"""Request and response models of the API (Pydantic validates every request before it reaches the code)."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class GameInput(BaseModel):
    """What a developer knows about their game before launch."""
    price: float = Field(ge=0, le=500, description="Launch price in USD; 0 = free to play", examples=[14.99])
    release_date: date = Field(description="Planned release date", examples=["2027-03-12"])
    genres: list[str] = Field(min_length=1, description="Steam genres", examples=[["Indie", "Adventure", "RPG"]])
    categories: list[str] = Field(default_factory=list, description="Steam features, e.g. Single-player",
                                  examples=[["Single-player", "Steam Achievements", "Steam Cloud"]])
    languages: list[str] = Field(default_factory=lambda: ["English"], min_length=1,
                                 description="Interface / subtitle languages", examples=[["English", "German"]])
    audio_languages: list[str] = Field(default_factory=list, description="Languages with full audio")
    windows: bool = True
    mac: bool = False
    linux: bool = False
    achievements: int = Field(0, ge=0, le=10000)
    screenshots: int = Field(5, ge=0, le=200, description="Screenshots on the store page")
    description_length: int = Field(1500, ge=0, le=100000,
                                    description="Characters in the store page's 'About this game' text")
    required_age: int = Field(0, ge=0, le=21)
    mature_content: bool = Field(False, description="Has mature content descriptors")
    uses_ai: bool = Field(False, description="Discloses AI-generated content")
    developer_prior_games: int = Field(0, ge=0, le=1000, description="Games the developer released on Steam before")
    publisher_prior_games: int = Field(0, ge=0, le=10000, description="Games the publisher released on Steam before")
    self_published: bool = True

    @model_validator(mode="after")
    def at_least_one_platform(self) -> "GameInput":
        if not (self.windows or self.mac or self.linux):
            raise ValueError("select at least one platform")
        return self

    def to_raw(self) -> dict[str, Any]:
        """Field names used by the feature code (the notebook's cleaned table)."""
        return {"price": self.price, "release_month": self.release_date.month,
                "release_weekday": self.release_date.weekday(), "required_age": self.required_age,
                "mature_content": self.mature_content, "uses_ai": self.uses_ai, "windows": self.windows,
                "mac": self.mac, "linux": self.linux, "languages": self.languages,
                "audio_languages": self.audio_languages, "achievements": self.achievements,
                "n_screenshots": self.screenshots, "about_length": self.description_length,
                "genres": self.genres, "categories": self.categories,
                "dev_prior_games": self.developer_prior_games, "pub_prior_games": self.publisher_prior_games,
                "self_published": self.self_published}


class FactorOut(BaseModel):
    feature: str
    label: str
    value: Any
    impact: float = Field(description="SHAP value in log-odds; > 0 raises the success chance")


class PredictionOut(BaseModel):
    success_probability: float = Field(description="Calibrated probability of >= 100 reviews and >= 70% positive")
    risk_level: Literal["low", "moderate", "high"] = Field(
        description="Outlook band: high = at or above the success threshold, moderate = at or above the 2023 "
                    "average, low = below the 2023 average (a chance of success, not a risk score)")
    outlook: str = Field(description="The band in words, e.g. 'below the 2023 average'")
    predicted_success: bool
    decision_threshold: float
    recent_base_rate: float = Field(description="Share of 2023 releases that succeeded, for comparison")
    segment: dict[str, Any]
    top_positive_factors: list[FactorOut]
    top_negative_factors: list[FactorOut]
    warnings: list[str]
    model_version: str


class AskInput(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["How much is the Steam Direct fee?"])
    top_k: int | None = Field(None, ge=1, le=10)
    category: str | None = Field(None, description="Only search one documentation category, e.g. pricing")


class SourceOut(BaseModel):
    number: int
    title: str
    section: str
    url: str
    score: float
    excerpt: str


class AskOut(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[SourceOut]
    retrieved: list[SourceOut]


class SearchOut(BaseModel):
    query: str
    results: list[SourceOut]


class AgentChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=4000,
                         examples=["Pixel-art roguelike deckbuilder, $19.99, English only, release in October"])
    thread_id: str | None = Field(None, max_length=64, description="omit to start a new conversation")
    game: GameInput | None = Field(None, description="Complete game details, e.g. a scenario chosen in the strategy "
                                                     "simulation; the agent then plans for exactly this game")


class AgentConfirmInput(BaseModel):
    thread_id: str = Field(max_length=64)
    approve: bool


class AgentOut(BaseModel):
    thread_id: str
    status: str | None
    reply: str
    trace: list[dict[str, Any]]
    prediction: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    milestones: list[dict[str, Any]] | None = None
    similar_games: list[dict[str, Any]] | None = None
    sources: list[dict[str, Any]] | None = None
    notices: list[str] | None = Field(None, description="Timeline conflicts and missing evidence the user must see")
    plan_id: str | None = None
