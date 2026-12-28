"""Thin HTTP client for the FastAPI backend.

The frontend never touches the model, the database or the LLM directly: everything goes through the
backend's REST API, whose address comes from the BACKEND_URL environment variable
(http://backend:8000 inside Docker Compose, http://localhost:8000 when run locally).
"""
from __future__ import annotations

import json
import os
from typing import Any

import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"X-Client": "ui"}       # the backend records which requests came from the web UI


class APIError(Exception):
    """A request failed; the message is safe to show to the user."""


def _request(method: str, path: str, timeout: float = 30, **kwargs) -> requests.Response:
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=timeout, headers=HEADERS, **kwargs)
    except requests.ConnectionError as exc:
        raise APIError(f"Cannot reach the backend at {BACKEND_URL}. Is it running?") from exc
    except requests.Timeout as exc:
        raise APIError("The backend took too long to answer. Please try again.") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text[:300]
        if isinstance(detail, list):        # FastAPI validation errors
            detail = "; ".join(f"{'.'.join(str(x) for x in d['loc'][1:])}: {d['msg']}" for d in detail)
        raise APIError(f"{detail} (HTTP {response.status_code})")
    return response


def health() -> dict[str, Any]:
    return _request("GET", "/health", timeout=5).json()


def options() -> dict[str, Any]:
    return _request("GET", "/options").json()


def model_info() -> dict[str, Any]:
    return _request("GET", "/model/info").json()


def predict(game: dict[str, Any]) -> dict[str, Any]:
    return _request("POST", "/predict", json=game).json()


def ask(question: str, category: str | None = None, top_k: int | None = None) -> dict[str, Any]:
    return _request("POST", "/rag/ask", timeout=90,
                    json={"question": question, "category": category, "top_k": top_k}).json()


def agent_chat(message: str, thread_id: str | None, game: dict[str, Any] | None = None) -> dict[str, Any]:
    """One agent turn; `game` hands over complete game details (a scenario from the strategy simulation)."""
    body = {"message": message, "thread_id": thread_id, **({"game": game} if game else {})}
    return _request("POST", "/agent/chat", timeout=180, json=body).json()


def agent_confirm(thread_id: str, approve: bool) -> dict[str, Any]:
    return _request("POST", "/agent/confirm", timeout=90, json={"thread_id": thread_id, "approve": approve}).json()


def list_plans(limit: int = 50) -> list[dict[str, Any]]:
    return _request("GET", "/plans", params={"limit": limit}).json()


def list_requests(limit: int = 50) -> list[dict[str, Any]]:
    return _request("GET", "/requests", params={"limit": limit}).json()


def get_plan(plan_id: str) -> dict[str, Any]:
    return _request("GET", f"/plans/{plan_id}").json()


def plan_file(plan_id: str, kind: str) -> bytes:
    """kind: 'calendar.ics' or 'report.pdf'"""
    return _request("GET", f"/plans/{plan_id}/{kind}").content


def services():
    return _request("GET", "/services", timeout=10).json()


def agent_events(message, thread_id, game=None):
    body = {"message": message, "thread_id": thread_id, "game": game}
    try:
        with _request("POST", "/agent/chat/stream", timeout=180, json=body, stream=True) as response:
            for line in response.iter_lines(chunk_size=1):
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "error":
                    raise APIError("The advisor stopped. Please retry your request.")
                yield event
                if event["type"] == "result":
                    return
    except (requests.RequestException, ValueError) as exc:
        raise APIError("Lost the connection to the advisor. Please try again.") from exc
    raise APIError("The advisor disconnected before returning a result.")
