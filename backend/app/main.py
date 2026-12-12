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
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response

from app.config import settings
from app.db import MemoryStore, MongoStore, Store
from app.ml.predictor import SuccessPredictor
from app.schemas import (AgentChatInput, AgentConfirmInput, AgentOut, AskInput, AskOut, GameInput, PredictionOut,
                         SearchOut, SourceOut)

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


@lru_cache(maxsize=1)
def get_store() -> Store:
    """MongoDB when reachable; otherwise an in-memory store so the API still works (plans are then not kept)."""
    try:
        return MongoStore()
    except Exception:
        log.exception("MongoDB not reachable, using in-memory storage")
        return MemoryStore()


@lru_cache(maxsize=1)
def _agent():
    from app.agent.graph import AgentDeps, LaunchAgent
    from app.agent.llm import StructuredLLM
    from app.ml.similar import SimilarGames
    return LaunchAgent(AgentDeps(llm=StructuredLLM(), predictor=get_predictor(), similar=SimilarGames(),
                                 rag=_rag_service, store=get_store()))


def get_agent():
    if not settings.has_gemini_key:
        raise HTTPException(503, "the agent is not configured: GEMINI_API_KEY is missing")
    return _agent()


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
    return predictor.predict_payload(game.to_raw())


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


# ---------------------------------------------------------------- agent
@app.post("/agent/chat", response_model=AgentOut, tags=["agent"])
def agent_chat(body: AgentChatInput, agent=Depends(get_agent)):
    """One conversation turn. Keep the returned thread_id to continue the same conversation.

    status: answered (docs answer or small talk), needs_info (the agent asks back),
    awaiting_confirmation (a plan is ready; call /agent/confirm), error.
    """
    try:
        return agent.chat(body.thread_id or uuid.uuid4().hex, body.message)
    except Exception as exc:
        log.exception("agent turn failed")
        raise HTTPException(502, f"the agent failed: {type(exc).__name__}") from exc


@app.post("/agent/confirm", response_model=AgentOut, tags=["agent"])
def agent_confirm(body: AgentConfirmInput, agent=Depends(get_agent)):
    """Human in the loop: approve (save plan, create calendar and PDF) or reject the pending plan."""
    try:
        return agent.confirm(body.thread_id, body.approve)
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc


# ---------------------------------------------------------------- saved plans
def _plan_or_404(plan_id: str, store: Store) -> dict:
    plan = store.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, f"no plan with id {plan_id}")
    return plan


@app.get("/plans", tags=["plans"])
def list_plans(limit: int = 20, store: Store = Depends(get_store)):
    return store.list_plans(min(max(limit, 1), 100))


@app.get("/plans/{plan_id}", tags=["plans"])
def get_plan(plan_id: str, store: Store = Depends(get_store)):
    plan = _plan_or_404(plan_id, store)
    plan.pop("report_pdf", None)
    plan.pop("calendar_ics", None)
    return plan


@app.get("/plans/{plan_id}/calendar.ics", tags=["plans"])
def plan_calendar(plan_id: str, store: Store = Depends(get_store)):
    plan = _plan_or_404(plan_id, store)
    return Response(plan["calendar_ics"], media_type="text/calendar",
                    headers={"Content-Disposition": f'attachment; filename="launch_plan_{plan_id}.ics"'})


@app.get("/plans/{plan_id}/report.pdf", tags=["plans"])
def plan_report(plan_id: str, store: Store = Depends(get_store)):
    plan = _plan_or_404(plan_id, store)
    return Response(plan["report_pdf"], media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="launch_plan_{plan_id}.pdf"'})
