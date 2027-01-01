"""Agent tests without network: scripted LLM, fake RAG, in-memory database, real model."""
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.agent.actions import research_queries
from app.agent.tools import PredictionAPI
from app.agent.graph import CitationReview, Support, AgentDeps, GameDraft, LaunchAgent, PlanAction, PlanDraft, Understanding
from app.db import MemoryStore
from app.main import app, get_agent, get_store
from app.ml.predictor import SuccessPredictor
from app.ml.similar import SimilarGames
from app.rag.pipeline import RAGAnswer, Source

TODAY = date(2026, 12, 12)


class ScriptedLLM:
    """Plays the LLM: understands a few fixed messages and writes a fixed plan."""
    def __init__(self, fail_plan: bool = False):
        self.fail_plan = fail_plan
        self.calls: list[str] = []

    def __call__(self, system, prompt, schema):
        self.calls.append(schema.__name__)
        message = prompt.split("User's latest message:")[-1].lower()
        if schema is CitationReview:
            return CitationReview(supported=[Support(action=1, source=1, quote="Read this official Steamworks guidance")])
        if schema is Understanding:
            if "fee" in message:
                return Understanding(intent="docs_question", docs_question="How much is the Steam Direct fee?")
            if "deckbuilder" in message:
                return Understanding(intent="evaluate_game", game=GameDraft(
                    name="Card Crawler", genres=["Indie", "Strategy"], languages=["English"]))
            if "19.99" in message:
                return Understanding(intent="evaluate_game", game=GameDraft(price=19.99, release_date="2027-10-15"))
            return Understanding(intent="other")
        if schema is PlanDraft:
            if self.fail_plan:
                raise RuntimeError("503 UNAVAILABLE")
            return PlanDraft(headline="Fix localisation before launch", summary="Focus on languages.",
                             actions=[PlanAction(title="Add languages", why="Number of languages",
                                                 what_to_do="Localize into Simplified Chinese.", sources=[1, 99])])
        raise AssertionError(schema)


class FakeRAG:
    def __init__(self):
        self.queries: list[tuple[str, str | None]] = []

    def retrieve(self, question, top_k=None, category=None):
        self.queries.append((question, category))
        return [Source(1, f"Doc for {category}", "Overview", f"https://partner.steamgames.com/doc/{category}", 0.9,
                       f"Read this official Steamworks guidance about {category}.")]

    def ask(self, question, top_k=None, category=None):
        s = Source(1, "Steam Direct Fee", "Overview", "https://partner.steamgames.com/doc/gettingstarted/appfee",
                   0.9, "The fee is $100.")
        return RAGAnswer(question, "The Steam Direct fee is $100 USD [1].", refused=False, cited=[s], retrieved=[s])


# the agent's prediction tool calls the real POST /predict endpoint (in-process HTTP via TestClient)
API_CLIENT = TestClient(app)
app.dependency_overrides[get_store] = MemoryStore
PREDICT_API = PredictionAPI("http://testserver", client=API_CLIENT)


@pytest.fixture(scope="module")
def predictor():
    return SuccessPredictor()


@pytest.fixture(scope="module")
def similar():
    return SimilarGames()


def make_agent(predictor, similar, **llm_kwargs):
    rag, store, llm = FakeRAG(), MemoryStore(), ScriptedLLM(**llm_kwargs)
    agent = LaunchAgent(AgentDeps(llm=llm, predictor=predictor, similar=similar, rag=lambda: rag, store=store,
                                  today=lambda: TODAY, predict_api=PREDICT_API))
    return agent, rag, store, llm


def test_docs_question_is_answered_with_citations(predictor, similar):
    agent, _, store, _ = make_agent(predictor, similar)
    out = agent.chat("t1", "How much is the fee to publish?")
    assert out["status"] == "answered" and "[1]" in out["reply"]
    assert out["sources"][0]["url"].endswith("appfee") and "prediction" not in out
    assert store.runs and store.runs[0]["status"] == "answered"


def test_missing_details_then_plan_then_confirm(predictor, similar):
    agent, rag, store, llm = make_agent(predictor, similar)

    first = agent.chat("t2", "My game is a pixel-art roguelike deckbuilder")
    assert first["status"] == "needs_info"
    assert "price" in first["reply"] and "release date" in first["reply"]

    second = agent.chat("t2", "It costs $19.99 and comes out next October")
    assert second["status"] == "awaiting_confirmation"
    assert 0 <= second["prediction"]["success_probability"] <= 1
    tools = [s["tool"] for s in second["trace"]]
    assert {"predict_game_success", "find_similar_games", "search_steam_docs", "llm"} <= set(tools)
    # research is driven by the negative SHAP factors: one query per factor group + one for the risk branch
    expected = research_queries(second["prediction"]["top_negative_factors"], second["prediction"]["risk_level"])
    assert [q for q, _ in rag.queries] == [q["question"] for q in expected]
    # invalid citation numbers from the LLM are removed
    assert second["plan"]["actions"][0]["sources"] == [1]
    assert second["milestones"][0]["date"] > TODAY.isoformat()
    assert not store.plans                                    # nothing is saved before the user confirms

    reminder = agent.chat("t2", "hello?")
    assert "confirm" in reminder["reply"].lower() and llm.calls.count("Understanding") == 2

    done = agent.confirm("t2", approve=True)
    assert done["status"] == "saved"
    plan = store.get_plan(done["plan_id"])
    assert plan["game_name"] == "Card Crawler"
    assert plan["report_pdf"].startswith(b"%PDF")
    assert plan["calendar_ics"].count("BEGIN:VEVENT") == len(plan["milestones"])
    assert [s["tool"] for s in done["trace"]] == ["create_launch_calendar", "generate_pdf_report", "save_launch_plan"]


def test_reject_saves_nothing(predictor, similar):
    agent, _, store, _ = make_agent(predictor, similar)
    agent.chat("t3", "roguelike deckbuilder")
    agent.chat("t3", "$19.99, October")
    out = agent.confirm("t3", approve=False)
    assert out["status"] == "rejected" and not store.plans
    with pytest.raises(LookupError):
        agent.confirm("t3", approve=True)


def test_plan_falls_back_when_llm_fails(predictor, similar):
    agent, _, _, _ = make_agent(predictor, similar, fail_plan=True)
    agent.chat("t4", "roguelike deckbuilder")
    out = agent.chat("t4", "$19.99, October")
    assert out["status"] == "awaiting_confirmation"
    assert out["plan"]["actions"] and "fallback" in str(out["trace"][-1])


def test_agent_api_endpoints(predictor, similar):
    agent, _, store, _ = make_agent(predictor, similar)
    app.dependency_overrides[get_agent] = lambda: agent
    app.dependency_overrides[get_store] = lambda: store
    try:
        with TestClient(app) as client:
            r = client.post("/agent/chat", json={"message": "roguelike deckbuilder"}).json()
            thread = r["thread_id"]
            assert r["status"] == "needs_info"
            r = client.post("/agent/chat", json={"message": "$19.99 in October", "thread_id": thread}).json()
            assert r["status"] == "awaiting_confirmation"
            r = client.post("/agent/confirm", json={"thread_id": thread, "approve": True}).json()
            plan_id = r["plan_id"]
            assert client.get("/plans").json()[0]["id"] == plan_id
            assert "report_pdf" not in client.get(f"/plans/{plan_id}").json()
            ics = client.get(f"/plans/{plan_id}/calendar.ics")
            assert ics.headers["content-type"].startswith("text/calendar")
            assert client.get(f"/plans/{plan_id}/report.pdf").content.startswith(b"%PDF")
            assert client.get("/plans/nope").status_code == 404
            assert client.post("/agent/confirm", json={"thread_id": thread, "approve": True}).status_code == 409
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides[get_store] = MemoryStore


def test_prediction_goes_through_the_api_endpoint(predictor, similar):
    store = MemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    try:
        agent, *_ = make_agent(predictor, similar)
        agent.chat("t-api", "roguelike deckbuilder")
        out = agent.chat("t-api", "$19.99 in October")
        step = next(s for s in out["trace"] if s["tool"] == "predict_game_success")
        assert step["input"]["endpoint"] == "POST /predict"
        logged = store.list_requests()
        assert logged and logged[0]["type"] == "predict" and logged[0]["client"] == "agent"
    finally:
        app.dependency_overrides[get_store] = MemoryStore


def test_prediction_service_down_is_reported(predictor, similar):
    def down(_game):
        raise ConnectionError("prediction API unreachable")
    agent, *_ = make_agent(predictor, similar)
    agent.deps.predict_api = down
    agent.chat("t-down", "roguelike deckbuilder")
    out = agent.chat("t-down", "$19.99 in October")
    assert out["status"] == "error" and not out.get("plan")
    assert any(s.get("error") for s in out["trace"])
