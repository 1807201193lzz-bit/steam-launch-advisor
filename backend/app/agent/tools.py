"""Clients the agent uses to reach the application's own services.

The prediction tool calls the model through its REST endpoint (POST /predict), exactly like any other
client of the API, instead of loading the model itself. The agent and the model therefore stay
decoupled: the model service could move to its own container or be replaced without touching the agent.
"""
from __future__ import annotations

from typing import Any

import httpx

AGENT_HEADER = {"X-Client": "agent"}     # lets the API log which requests came from the agent


class PredictionAPI:
    """Tool `predict_game_success`: POST the game to the prediction endpoint and return its JSON."""

    def __init__(self, base_url: str, timeout_s: float = 30.0, client: Any | None = None):
        self.url = base_url.rstrip("/") + "/predict"
        self.timeout_s = timeout_s
        self.client = client          # tests pass FastAPI's TestClient; normally a fresh httpx call

    def __call__(self, game: dict[str, Any]) -> dict[str, Any]:
        if self.client is not None:
            reply = self.client.post("/predict", json=game, headers=AGENT_HEADER)
        else:
            reply = httpx.post(self.url, json=game, headers=AGENT_HEADER, timeout=self.timeout_s)
        reply.raise_for_status()
        return reply.json()
