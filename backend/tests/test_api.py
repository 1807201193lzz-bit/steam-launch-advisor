"""API tests: the real model for /predict, a fake RAG service (no network, no API key) for /rag/*."""
import pytest
from fastapi.testclient import TestClient

from app.db import MemoryStore
from app.main import app, get_rag_service, get_store
from app.rag.pipeline import RAGAnswer, Source

GAME = {
    "price": 14.99, "release_date": "2027-03-12", "genres": ["Indie", "Adventure", "RPG"],
    "categories": ["Single-player", "Steam Achievements", "Steam Cloud", "Full controller support"],
    "languages": ["English", "German", "French", "Simplified Chinese", "Japanese"],
    "achievements": 30, "screenshots": 10, "description_length": 2500,
}


class FakeRAG:
    def __init__(self):
        self.source = Source(1, "Steam Direct Fee", "Overview", "https://partner.steamgames.com/doc/gettingstarted/appfee",
                             0.91, "The Steam Direct fee is $100 USD per product.")

    def retrieve(self, question, top_k=None, category=None):
        return [self.source]

    def ask(self, question, top_k=None, category=None):
        if "shader" in question:
            return RAGAnswer(question, "I could not find this.", refused=True, retrieved=[self.source])
        return RAGAnswer(question, "The fee is $100 USD [1].", refused=False, cited=[self.source],
                         retrieved=[self.source])


@pytest.fixture(scope="module")
def client():
    app.dependency_overrides[get_rag_service] = FakeRAG
    app.dependency_overrides[get_store] = MemoryStore      # tests never write to the real database
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_and_options(client):
    assert client.get("/health").json()["status"] == "ok"
    opts = client.get("/options").json()
    assert "Indie" in opts["genres"] and "Single-player" in opts["categories"]
    assert len(opts["segments"]) == 8


def test_predict_returns_calibrated_probability_and_factors(client):
    r = client.post("/predict", json=GAME)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["success_probability"] <= 1
    assert body["risk_level"] in {"low", "moderate", "high"}
    assert body["predicted_success"] == (body["success_probability"] >= body["decision_threshold"])
    assert body["top_positive_factors"] and all(f["impact"] > 0 for f in body["top_positive_factors"])
    assert all(f["impact"] < 0 for f in body["top_negative_factors"])
    assert body["segment"]["name"]


def test_more_localisation_and_content_raises_probability(client):
    """Sanity check of the model's direction: a minimal store page should score lower."""
    weak = {**GAME, "languages": ["English"], "achievements": 0, "screenshots": 2, "description_length": 200,
            "categories": ["Single-player"]}
    p_full = client.post("/predict", json=GAME).json()["success_probability"]
    p_weak = client.post("/predict", json=weak).json()["success_probability"]
    assert p_full > p_weak


def test_predict_warns_about_leaky_or_unknown_inputs(client):
    body = client.post("/predict", json={**GAME, "genres": ["Indie", "Puzzle"],
                                         "categories": ["Single-player", "Steam Trading Cards"]}).json()
    text = " ".join(body["warnings"])
    assert "Puzzle" in text and "Steam Trading Cards" in text


@pytest.mark.parametrize("bad", [
    {"price": -1}, {"genres": []}, {"windows": False, "mac": False, "linux": False}, {"release_date": "soon"},
])
def test_predict_rejects_invalid_input(client, bad):
    assert client.post("/predict", json={**GAME, **bad}).status_code == 422


def test_rag_ask_returns_answer_with_citations(client):
    body = client.post("/rag/ask", json={"question": "How much is the Steam Direct fee?"}).json()
    assert body["refused"] is False and "[1]" in body["answer"]
    assert body["citations"][0]["url"].startswith("https://partner.steamgames.com/doc/")


def test_rag_ask_refusal_and_category_validation(client):
    assert client.post("/rag/ask", json={"question": "Which shader language is best?"}).json()["refused"] is True
    assert client.post("/rag/ask", json={"question": "fees?", "category": "nope"}).status_code == 422


def test_rag_search(client):
    body = client.post("/rag/search", json={"question": "Steam Direct fee", "top_k": 3}).json()
    assert body["results"][0]["title"] == "Steam Direct Fee"


def test_predictions_and_questions_are_recorded():
    store = MemoryStore()
    app.dependency_overrides[get_rag_service] = FakeRAG
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as c:
        c.post("/predict", json=GAME, headers={"X-Client": "agent"})
        c.post("/rag/ask", json={"question": "How much is the fee?"})
        logged = c.get("/requests").json()
    app.dependency_overrides.clear()
    assert [r["type"] for r in logged] == ["ask", "predict"] or {r["type"] for r in logged} == {"ask", "predict"}
    pred = next(r for r in logged if r["type"] == "predict")
    assert pred["client"] == "agent" and 0 <= pred["response"]["success_probability"] <= 1
    ask = next(r for r in logged if r["type"] == "ask")
    assert ask["client"] == "api" and ask["response"]["citations"]
