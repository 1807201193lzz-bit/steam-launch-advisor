"""MongoDB storage for the agent's outputs.

Collections (database settings.mongodb_db, the same one that holds the RAG vectors):
  launch_plans   confirmed launch plans, including the generated calendar (.ics) and PDF report
  agent_runs     every agent turn with its full tool trace (what was called, with which input, the output)
  requests       every call to /predict and /rag/ask: the user's input, the result, and who called (UI or agent)

`MemoryStore` has the same interface for tests and for running without a database.
"""
from __future__ import annotations

import copy
import time
import uuid
from threading import Lock
from pymongo.errors import ConnectionFailure, PyMongoError
from datetime import datetime, timezone
from typing import Any, Protocol


class Store(Protocol):
    def save_plan(self, plan: dict[str, Any]) -> str: ...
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
        self.client = MongoClient(uri or settings.mongodb_uri, serverSelectionTimeoutMS=2000)
        db = self.client[db_name or settings.mongodb_db]
        self.plans, self.runs, self.requests = db["launch_plans"], db["agent_runs"], db["requests"]
        try:
            self.runs.create_index("thread_id")
            self.requests.create_index("created_at")
            self.plans.create_index("created_at")
        except Exception:
            self.client.close()
            raise

    def save_plan(self, plan: dict[str, Any]) -> str:
        self.plans.insert_one({"_id": plan["id"], **plan})
        return plan["id"]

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


class RecoveringStore:
    """Retry on subsequent operations. Replay pending writes once, even after ambiguous timeouts."""

    def __init__(self, factory=MongoStore, retry_seconds=5):
        self.factory = factory
        self.retry_seconds = retry_seconds
        self.retry_at = 0.0
        self.lock = Lock()
        self.mongo = None
        self.pending = MemoryStore()

    def _offline(self):
        if self.mongo is not None:
            self.mongo.client.close()
        self.mongo = None
        self.retry_at = time.monotonic() + self.retry_seconds

    def _connect(self):
        if self.mongo is None and time.monotonic() >= self.retry_at:
            try:
                self.mongo = self.factory()
                self._replay()
            except PyMongoError:
                self._offline()
        return self.mongo

    def _replay(self):
        if self.pending.plans or self.pending.runs or self.pending.requests:
            for plan in self.pending.plans.values():
                self.mongo.plans.replace_one({"_id": plan["id"]}, plan, upsert=True)
            for coll, rows in [(self.mongo.runs, self.pending.runs), (self.mongo.requests, self.pending.requests)]:
                for row in rows:
                    coll.replace_one({"_id": row["_id"]}, row, upsert=True)
            self.pending = MemoryStore()

    def connected(self):
        with self.lock:
            try:
                db = self._connect()
                if db:
                    db.client.admin.command("ping")
                return db
            except PyMongoError:
                self._offline()
                return None

    def _call(self, method, *args):
        with self.lock:
            try:
                db = self._connect()
                if db:
                    return getattr(db, method)(*args)
            except ConnectionFailure:
                self._offline()
            return getattr(self.pending, method)(*args)

    def save_plan(self, plan):
        return self._call("save_plan", plan)

    def get_plan(self, plan_id):
        return self._call("get_plan", plan_id)

    def list_plans(self, limit=20):
        return self._call("list_plans", limit)

    def log_run(self, run):
        self._call("log_run", {**run, "_id": uuid.uuid4().hex})

    def log_request(self, entry):
        self._call("log_request", {**entry, "_id": uuid.uuid4().hex})

    def list_requests(self, limit=50):
        return [{k: v for k, v in row.items() if k != "_id"} for row in self._call("list_requests", limit)]
