"""Central configuration, read from environment variables (and from the project's .env file when present).

Secrets (API keys, database passwords) are never written in code: they only live in .env or in the
container's environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")  # no-op if the file does not exist (e.g. inside Docker)


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/?directConnection=true")
    mongodb_db: str = os.getenv("MONGODB_DB", "steam_advisor")
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    fallback_chat_model: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")   # "" disables it
    # base URL of the prediction API used by the agent's prediction tool (the backend calls its own endpoint)
    predict_api_url: str = os.getenv("PREDICT_API_URL", "http://localhost:8000")
    embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    embed_dim: int = int(os.getenv("EMBED_DIM", "768"))
    # RAG defaults (chosen in the evaluation, see backend/eval)
    chunk_words: int = int(os.getenv("RAG_CHUNK_WORDS", "350"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))

    @property
    def has_gemini_key(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


settings = Settings()


def collection_name(chunk_words: int, overlap: int) -> str:
    """One collection per chunking configuration, so different chunk sizes can be compared side by side."""
    return f"docs_w{chunk_words}_o{overlap}"


VECTOR_INDEX_NAME = "vector_index"
FULLTEXT_INDEX_NAME = "fulltext_index"
