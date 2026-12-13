"""MongoDB storage for the agent's outputs.

Collections (database settings.mongodb_db, the same one that holds the RAG vectors):
  launch_plans   confirmed launch plans, including the generated calendar (.ics) and PDF report
  agent_runs     every agent turn with its full tool trace (what was called, with which input, the output)
  requests       every call to /predict and /rag/ask: the user's input, the result, and who called (UI or agent)

`MemoryStore` has the same interface for tests and for running without a database.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Protocol


class Store(Protocol):
    def save_plan(self, plan: dict[str, Any]) -> str: ...
    def update_plan(self, plan_id: str, fields: dict[str, Any]) -> None: ...
    def get_plan(self, plan_id: str) -> dict[str, Any] | None: ...
    def list_plans(self, limit: int = 20) -> list[dict[str, Any]]: ...
    def log_run(self, run: dict[str, Any]) -> None: ...
    def log_request(self, entry: dict[str, Any]) -> None: ...
    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]: ...


SUMMARY_FIELDS = ("id", "game_name", "created_at", "prediction.success_probability", "prediction.risk_level",
                  "plan.headline")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MongoStore:
    def __init__(self, uri: str | None = None, db_name: str | None = None):
        from pymongo import MongoClient

        from app.config import settings
        self.client = MongoClient(uri or settings.mongodb_uri, serverSelectionTimeoutMS=8000)
        db = self.client[db_name or settings.mongodb_db]
        self.plans, self.runs, self.requests = db["launch_plans"], db["agent_runs"], db["requests"]
        self.runs.create_index("thread_id")
        self.requests.create_index("created_at")
        self.plans.create_index("created_at")

    def save_plan(self, plan: dict[str, Any]) -> str:
        self.plans.insert_one({"_id": plan["id"], **plan})
        return plan["id"]

    def update_plan(self, plan_id: str, fields: dict[str, Any]) -> None:
        self.plans.update_one({"_id": plan_id}, {"$set": fields})

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        doc = self.plans.find_one({"_id": plan_id})
        if doc:
            doc.pop("_id")
            if "report_pdf" in doc:
                doc["report_pdf"] = bytes(doc["report_pdf"])
        return doc

    def list_plans(self, limit: int = 20) -> list[dict[str, Any]]:
        projection = {f: 1 for f in SUMMARY_FIELDS} | {"_id": 0}
        return list(self.plans.find({}, projection).sort("created_at", -1).limit(limit))

    def log_run(self, run: dict[str, Any]) -> None:
        self.runs.insert_one(copy.deepcopy(run))

    def log_request(self, entry: dict[str, Any]) -> None:
        self.requests.insert_one(copy.deepcopy(entry))

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self.requests.find({}, {"_id": 0}).sort("created_at", -1).limit(limit))


class MemoryStore:
    def __init__(self):
        self.plans: dict[str, dict[str, Any]] = {}
        self.runs: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def save_plan(self, plan: dict[str, Any]) -> str:
        self.plans[plan["id"]] = copy.deepcopy(plan)
        return plan["id"]

    def update_plan(self, plan_id: str, fields: dict[str, Any]) -> None:
        self.plans[plan_id].update(copy.deepcopy(fields))

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        return copy.deepcopy(self.plans.get(plan_id))

    def list_plans(self, limit: int = 20) -> list[dict[str, Any]]:
        plans = sorted(self.plans.values(), key=lambda p: p["created_at"], reverse=True)[:limit]
        return [{"id": p["id"], "game_name": p["game_name"], "created_at": p["created_at"],
                 "prediction": {k: p["prediction"][k] for k in ("success_probability", "risk_level")},
                 "plan": {"headline": p["plan"]["headline"]}} for p in plans]

    def log_run(self, run: dict[str, Any]) -> None:
        self.runs.append(copy.deepcopy(run))

    def log_request(self, entry: dict[str, Any]) -> None:
        self.requests.append(copy.deepcopy(entry))

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        return copy.deepcopy(sorted(self.requests, key=lambda r: r["created_at"], reverse=True)[:limit])
