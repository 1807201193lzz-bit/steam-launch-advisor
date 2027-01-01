"""Release checks without paid API calls or a running MongoDB."""
import json
from unittest.mock import MagicMock

import pytest
from fastapi import Response
from pymongo.errors import AutoReconnect

from app import main
from app.agent.graph import CitationReview, Support, review_actions
from app.db import MemoryStore, RecoveringStore
from app.rag.pipeline import Source, verified_answer
from app.rag.store import vector_ready


def test_reconnect_replays_after_partial_failure():
    mongo = MagicMock()
    mongo.requests.replace_one.side_effect = [AutoReconnect(), None]
    factory = MagicMock(side_effect=[AutoReconnect(), AutoReconnect(), mongo, mongo])
    store = RecoveringStore(factory, retry_seconds=0)
    store.save_plan({"id": "abc", "report_pdf": b"pdf", "calendar_ics": "calendar"})
    store.log_request({"created_at": "test"})
    assert store.connected() is None
    assert store.connected() is mongo
    assert not store.pending.plans and not store.pending.requests
    assert mongo.plans.replace_one.call_count == 2
    a, b = mongo.requests.replace_one.call_args_list
    assert a == b and b.kwargs["upsert"]
    assert mongo.plans.replace_one.call_args.args[0] == {"_id": "abc"}


def test_runtime_outage_uses_buffer():
    db = MagicMock()
    db.log_request.side_effect = AutoReconnect()
    store = RecoveringStore(lambda: db, retry_seconds=60)
    store.log_request({"created_at": "test"})
    assert store.list_requests() == [{"created_at": "test"}]
    assert store.connected() is None


def test_vector_probe_requires_a_search_result():
    client = MagicMock()
    coll = client.__getitem__.return_value.__getitem__.return_value
    coll.find_one.return_value = None
    assert not vector_ready(client)
    coll.find_one.return_value = {"embedding": [0.1] * main.settings.embed_dim}
    coll.aggregate.return_value = []
    assert not vector_ready(client)
    coll.aggregate.return_value = [{"_id": "one"}]
    assert vector_ready(client)
    assert "$vectorSearch" in coll.aggregate.call_args.args[0][0]


def test_temporary_memory_is_not_ready():
    response = Response()
    assert main.ready(response, MemoryStore())["storage"] == "Temporary memory"
    assert response.status_code == 503


def test_markdown_bold_does_not_break_verification():
    source = Source(1, "Rules", "Release", "https://example.org", 1, "Wait **30 days** after the increase.")
    def answer(quote):
        return verified_answer("wait?", json.dumps({"claims": [
            {"text": "Wait 30 days.", "source": 1, "quote": quote}]}), [source])
    assert answer("Wait 30 days after the increase.").cited
    assert answer("Wait 20 days after the increase.") is None


@pytest.mark.parametrize("quote", [None, "A fabricated quote about this rule", "Wait 30 days after the increase."])
def test_review_requires_support_and_verbatim_evidence(quote):
    plan = {"actions": [{"sources": [1]}, {"sources": []}]}
    sources = [{"number": 1, "content": "Wait **30 days** after the increase."}]
    def reviewer(system, prompt, schema):
        return CitationReview(supported=[Support(action=1, source=1, quote=quote)] if quote else [])
    accepted = quote == "Wait 30 days after the increase."
    assert review_actions(plan, sources, reviewer) == int(not accepted)
    assert len(plan["actions"]) == 1 + int(accepted)
    if accepted:
        assert plan["actions"][0]["evidence"] == [quote]


def test_reported_thresholds_match_serving():
    model = main.get_predictor()
    bands = model.model_info()["risk_bands"]
    assert f"{model.base_rate:.4f}" in bands["low"]
    assert f"{model.threshold:.4f}" in bands["high"]
    assert model.risk_level(0.28) == "moderate"
