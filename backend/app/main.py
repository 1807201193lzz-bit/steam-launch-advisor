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

import json
import logging
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response, StreamingResponse

from app.config import settings
from app.db import RecoveringStore, MongoStore, Store, now_iso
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
    return RecoveringStore()


@lru_cache(maxsize=1)
def _agent():
    from app.agent.graph import AgentDeps, LaunchAgent
    from app.agent.llm import StructuredLLM
    from app.ml.similar import SimilarGames
    from app.agent.tools import PredictionAPI
    return LaunchAgent(AgentDeps(llm=StructuredLLM(), predictor=get_predictor(), similar=SimilarGames(),
                                 rag=_rag_service, store=get_store(),
                                 predict_api=PredictionAPI(settings.predict_api_url)))


def get_agent():
    if not settings.has_gemini_key:
        raise HTTPException(503, "the agent is not configured: GEMINI_API_KEY is missing")
    return _agent()


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()          # load the model at start-up, not on the first request
    yield


app = FastAPI(title="Steam Indie Launch Advisor API", version="1.2.2", lifespan=lifespan,
              description="Predicts the launch success of an indie game on Steam and answers questions "
                          "about Steam's publishing rules with cited sources.")


# ---------------------------------------------------------------- general
@app.get("/health", tags=["general"])
def health(predictor: SuccessPredictor = Depends(get_predictor)):
    return {"status": "ok", "model_version": predictor.meta["version"], "rag_configured": settings.has_gemini_key}


@app.get("/services", tags=["general"])
def services(store: Store = Depends(get_store)):
    """Current database connectivity and Gemini configuration. Does not spend API quota."""
    storage = "Temporary memory"
    vector = "Unavailable"
    if isinstance(store, RecoveringStore):
        store = store.connected()
    if isinstance(store, MongoStore):
        try:
            from pymongo import timeout
            from app.rag.store import vector_ready
            with timeout(2):
                store.client.admin.command("ping")
                storage = "Connected"
                vector = "Ready" if vector_ready(store.client) else "Not ready"
        except Exception:
            if storage != "Connected":
                storage = "Unavailable"
    return {"storage": storage, "vector_search": vector, "gemini_configured": settings.has_gemini_key}


@app.get("/ready", tags=["general"])
def ready(response: Response, store: Store = Depends(get_store)):
    """Check actual vector retrieval and key presence, without calling Gemini."""
    status = services(store)
    if status["vector_search"] != "Ready" or not status["gemini_configured"]:
        response.status_code = 503
    return status


@app.get("/options", tags=["general"])
def options(predictor: SuccessPredictor = Depends(get_predictor)):
    """Values the model knows, for the frontend's input widgets."""
    cfg = predictor.cfg
    return {"genres": cfg.genre_vocab, "software_genres": sorted(cfg.software_genres),
            "categories": cfg.category_vocab, "languages": cfg.language_vocab,
            "segments": cfg.segment_names, "doc_categories": DOC_CATEGORIES}


def record(store: Store, kind: str, client: str | None, request: dict, response: dict) -> None:
    """Keep every prediction / question in MongoDB (collection `requests`). Never fails the request itself."""
    try:
        store.log_request({"created_at": now_iso(), "type": kind, "client": client or "api",
                           "request": request, "response": response})
    except Exception:
        log.exception("could not record the request")


# ---------------------------------------------------------------- prediction
@app.get("/model/info", tags=["prediction"])
def model_info(predictor: SuccessPredictor = Depends(get_predictor)):
    return predictor.model_info()


@app.post("/predict", response_model=PredictionOut, tags=["prediction"])
def predict(game: GameInput, predictor: SuccessPredictor = Depends(get_predictor),
            store: Store = Depends(get_store), x_client: str | None = Header(None)):
    """Calibrated success probability, risk level, market segment and the main factors (SHAP).

    Every call is stored in MongoDB (`requests`); the optional `X-Client` header says who called
    (`ui`, `agent`, or `api` when absent).
    """
    result = predictor.predict_payload(game.to_raw())
    record(store, "predict", x_client, game.model_dump(mode="json"),
           {k: result[k] for k in ("success_probability", "risk_level", "segment")})
    return result


# ---------------------------------------------------------------- RAG
def _check_category(category: str | None) -> None:
    if category and category not in DOC_CATEGORIES:
        raise HTTPException(422, f"unknown category '{category}'; use one of {DOC_CATEGORIES}")


@app.post("/rag/ask", response_model=AskOut, tags=["documentation"])
def rag_ask(body: AskInput, rag=Depends(get_rag_service), store: Store = Depends(get_store),
            x_client: str | None = Header(None)):
    """Answer from the Steamworks documentation, citing sources as [n]; refuses when the docs lack the answer.

    Every answered question is stored in MongoDB (`requests`).
    """
    _check_category(body.category)
    try:
        result = rag.ask(body.question, top_k=body.top_k, category=body.category).as_dict()
    except Exception as exc:
        log.exception("RAG question failed")
        raise HTTPException(502, f"the language model or database did not respond: {type(exc).__name__}") from exc
    record(store, "ask", x_client, body.model_dump(mode="json"),
           {"answer": result["answer"], "refused": result["refused"],
            "citations": [s["url"] for s in result["citations"]]})
    return result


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
        game = body.game.model_dump(mode="json") if body.game else None
        return agent.chat(body.thread_id or uuid.uuid4().hex, body.message, game=game)
    except Exception as exc:
        log.exception("agent turn failed")
        raise HTTPException(502, f"the agent failed: {type(exc).__name__}") from exc


@app.post("/agent/chat/stream", tags=["agent"], response_class=StreamingResponse)
def stream_chat(body: AgentChatInput, agent=Depends(get_agent)):
    """Newline-delimited JSON. Completed steps precede one final AgentOut or an error."""
    thread = body.thread_id or uuid.uuid4().hex
    game = body.game.model_dump(mode="json") if body.game else None

    def events():
        try:
            for event in agent.chat_events(thread, body.message, game):
                if event["type"] == "result":
                    event["result"] = AgentOut.model_validate(event["result"]).model_dump(mode="json")
                yield json.dumps(event) + "\n"
        except Exception:
            log.exception("Agent stream failed")
            yield '{"type":"error"}\n'

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/agent/confirm", response_model=AgentOut, tags=["agent"])
def agent_confirm(body: AgentConfirmInput, agent=Depends(get_agent)):
    """Human in the loop: approve (save plan, create calendar and PDF) or reject the pending plan."""
    try:
        return agent.confirm(body.thread_id, body.approve)
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc


# ---------------------------------------------------------------- history
@app.get("/requests", tags=["history"])
def list_requests(limit: int = 50, store: Store = Depends(get_store)):
    """Most recent predictions and questions stored in MongoDB, newest first."""
    return store.list_requests(min(max(limit, 1), 200))


# ---------------------------------------------------------------- saved plans
def _plan_or_404(plan_id: str, store: Store) -> dict:
    plan = store.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, f"no plan with id {plan_id}")
    return plan


@app.get("/plans", tags=["history"])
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
