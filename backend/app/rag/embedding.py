"""Gemini embedding components.

Gemini embeddings are asymmetric: documents are embedded with task type RETRIEVAL_DOCUMENT and questions with
RETRIEVAL_QUERY, which improves retrieval. Vectors are shortened to `embed_dim` dimensions (Matryoshka
representation) to keep storage small; cosine similarity is used, so the vectors need not be normalised.
"""
from __future__ import annotations

from haystack_integrations.components.embedders.google_genai import (
    GoogleGenAIDocumentEmbedder,
    GoogleGenAITextEmbedder,
)

from app.config import settings


def document_embedder(batch_size: int = 32, progress_bar: bool = True) -> GoogleGenAIDocumentEmbedder:
    return GoogleGenAIDocumentEmbedder(
        model=settings.embed_model, batch_size=batch_size, progress_bar=progress_bar,
        config={"task_type": "RETRIEVAL_DOCUMENT", "output_dimensionality": settings.embed_dim},
    )


def query_embedder() -> GoogleGenAITextEmbedder:
    return GoogleGenAITextEmbedder(
        model=settings.embed_model,
        config={"task_type": "RETRIEVAL_QUERY", "output_dimensionality": settings.embed_dim},
    )
