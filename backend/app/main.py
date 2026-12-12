"""FastAPI service: success prediction with SHAP explanations, and RAG over the Steamworks documentation.

Run locally (from the backend folder):
    uvicorn app.main:app --reload
Interactive API docs: http://localhost:8000/docs

The model is loaded once at start-up. The RAG service (Gemini + MongoDB) is created on first use, so
the prediction endpoints keep working when the API key or the database is not configured.
Endpoints are plain `def` functions: FastAPI runs them in a thread pool, so a slow Gemini call does
not block other requests.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from app.config import settings
from app.ml.predictor import SuccessPredictor
from app.schemas import AskInput, AskOut, GameInput, PredictionOut, SearchOut, SourceOut

log = logging.getLogger("steam_advisor")
DOC_CATEGORIES = ["policies", "pricing", "store_page", "localization", "release", "marketing", "events", "features"]


@lru_cache(maxsize=1)
def get_predictor() -> SuccessPredictor:
    return SuccessPredictor()


@lru_cache(maxsize=1)
def _rag_service():
    from app.rag.pipeline import build_rag_service
    return build_rag_service()


def get_rag_service():
    if not settings.has_gemini_key:
        raise HTTPException(503, "RAG is not configured: GEMINI_API_KEY is missing")
    try:
        return _rag_service()
    except Exception as exc:  # e.g. database unreachable
        log.exception("could not create the RAG service")
        raise HTTPException(503, f"RAG service unavailable: {type(exc).__name__}") from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()          # load the model at start-up, not on the first request
    yield


app = FastAPI(title="Steam Indie Launch Advisor API", version="1.0.0", lifespan=lifespan,
              description="Predicts the launch success of an indie game on Steam and answers questions "
                          "about Steam's publishing rules with cited sources.")


# ---------------------------------------------------------------- general
@app.get("/health", tags=["general"])
def health(predictor: SuccessPredictor = Depends(get_predictor)):
    return {"status": "ok", "model_version": predictor.meta["version"], "rag_configured": settings.has_gemini_key}


@app.get("/options", tags=["general"])
def options(predictor: SuccessPredictor = Depends(get_predictor)):
    """Values the model knows, for the frontend's input widgets."""
    cfg = predictor.cfg
    return {"genres": cfg.genre_vocab, "software_genres": sorted(cfg.software_genres),
            "categories": cfg.category_vocab, "languages": cfg.language_vocab,
            "segments": cfg.segment_names, "doc_categories": DOC_CATEGORIES}


# ---------------------------------------------------------------- prediction
@app.get("/model/info", tags=["prediction"])
def model_info(predictor: SuccessPredictor = Depends(get_predictor)):
    return predictor.model_info()


@app.post("/predict", response_model=PredictionOut, tags=["prediction"])
def predict(game: GameInput, predictor: SuccessPredictor = Depends(get_predictor)):
    """Calibrated success probability, risk level, market segment and the main factors (SHAP)."""
    result = predictor.predict(game.to_raw())
    return PredictionOut(
        success_probability=round(result.probability, 4), risk_level=result.risk_level,
        predicted_success=result.predicted_success, decision_threshold=predictor.threshold,
        recent_base_rate=predictor.base_rate, segment={"id": result.segment_id, "name": result.segment_name},
        top_positive_factors=[f.as_dict() for f in result.top_positive],
        top_negative_factors=[f.as_dict() for f in result.top_negative],
        warnings=result.warnings, model_version=predictor.meta["version"])


# ---------------------------------------------------------------- RAG
def _check_category(category: str | None) -> None:
    if category and category not in DOC_CATEGORIES:
        raise HTTPException(422, f"unknown category '{category}'; use one of {DOC_CATEGORIES}")


@app.post("/rag/ask", response_model=AskOut, tags=["documentation"])
def rag_ask(body: AskInput, rag=Depends(get_rag_service)):
    """Answer from the Steamworks documentation, citing sources as [n]; refuses when the docs lack the answer."""
    _check_category(body.category)
    try:
        return rag.ask(body.question, top_k=body.top_k, category=body.category).as_dict()
    except Exception as exc:
        log.exception("RAG question failed")
        raise HTTPException(502, f"the language model or database did not respond: {type(exc).__name__}") from exc


@app.post("/rag/search", response_model=SearchOut, tags=["documentation"])
def rag_search(body: AskInput, rag=Depends(get_rag_service)):
    """Retrieval only (no LLM): the most relevant documentation excerpts."""
    _check_category(body.category)
    try:
        sources = rag.retrieve(body.question, top_k=body.top_k, category=body.category)
    except Exception as exc:
        log.exception("RAG search failed")
        raise HTTPException(502, f"search failed: {type(exc).__name__}") from exc
    return SearchOut(query=body.question, results=[SourceOut(**s.as_dict()) for s in sources])
