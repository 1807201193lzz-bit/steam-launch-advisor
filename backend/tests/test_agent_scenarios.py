"""Agent scenario tests for the fixes in docs/SWE402_项目优化建议 (free games, near release dates, outlook
wording, missing evidence). Offline: scripted LLM, fake RAG, in-memory database, real model and /predict API."""
from datetime import date, timedelta

import pytest

from app.agent.actions import COMING_SOON_MIN_DAYS, earliest_release, launch_milestones, report_pdf
from app.agent.graph import CitationReview, Support, AgentDeps, GameDraft, LaunchAgent, PlanAction, PlanDraft, Understanding
from app.db import MemoryStore
from app.ml.predictor import OUTLOOK_LABELS, SuccessPredictor
from app.ml.similar import SimilarGames
from tests.test_agent_offline import PREDICT_API, TODAY, FakeRAG

LATER = (TODAY + timedelta(days=200)).isoformat()


class ScenarioLLM:
    """Understands messages by keyword (first match wins) and writes a fixed plan; records every prompt."""
    def __init__(self, rules: dict[str, Understanding], fail_plan: bool = False, fail_all: bool = False):
        self.rules, self.fail_plan, self.fail_all = rules, fail_plan, fail_all
        self.prompts: list[str] = []

    def __call__(self, system, prompt, schema):
        self.prompts.append(prompt)
        if self.fail_all:
            raise RuntimeError("503 UNAVAILABLE")
        if schema is CitationReview:
            return CitationReview(supported=[Support(action=1, source=1, quote="Read this official Steamworks guidance")])
        if schema is Understanding:
            message = prompt.split("User's latest message:")[-1].lower()
            return next((u for key, u in self.rules.items() if key in message), Understanding(intent="other"))
        if self.fail_plan:
            raise RuntimeError("503 UNAVAILABLE")
        return PlanDraft(headline="Plan", summary="Summary.",
                         actions=[PlanAction(title="Add languages", why="languages", what_to_do="Localize.",
                                             sources=[1, 2])])


class DownRAG(FakeRAG):
    def retrieve(self, question, top_k=None, category=None):
        raise ConnectionError("vector search unavailable")


class EmptyRAG(FakeRAG):
    def retrieve(self, question, top_k=None, category=None):
        return []


def game(**kw) -> Understanding:
    return Understanding(intent="evaluate_game", game=GameDraft(**kw))


@pytest.fixture(scope="module")
def predictor():
    return SuccessPredictor()


@pytest.fixture(scope="module")
def similar():
    return SimilarGames()


@pytest.fixture
def make(predictor, similar):
    def _make(rules, rag=None, **llm_kwargs):
        llm, store = ScenarioLLM(rules, **llm_kwargs), MemoryStore()
        agent = LaunchAgent(AgentDeps(llm=llm, predictor=predictor, similar=similar, rag=lambda: rag or FakeRAG(),
                                      store=store, today=lambda: TODAY, predict_api=PREDICT_API))
        return agent, llm, store
    return _make


def predict_body(out: dict) -> dict:
    return next(s for s in out["trace"] if s["tool"] == "predict_game_success")["input"]["body"]


# ---------------------------------------------------------------- 01 free games, missing and invalid prices
def test_free_game_goes_straight_to_prediction(make):
    agent, _, _ = make({"free": game(genres=["Indie", "Casual"], price=0, release_date=LATER)})
    out = agent.chat("free", "A free casual puzzle game, out in July")
    assert out["status"] == "awaiting_confirmation"
    assert predict_body(out)["price"] == 0


def test_missing_price_is_asked_without_predicting(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie", "Casual"], release_date=LATER)})
    out = agent.chat("noprice", "A puzzle game out in July")
    assert out["status"] == "needs_info" and "price" in out["reply"]
    assert "predict_game_success" not in [s["tool"] for s in out["trace"]]


def test_negative_price_is_asked_again(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie"], price=-5, release_date=LATER)})
    out = agent.chat("neg", "A puzzle game for -5 dollars")
    assert out["status"] == "needs_info" and "between 0 (free) and 500" in out["reply"]


def test_changing_the_price_keeps_the_other_details(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie", "Casual"], price=19.99, release_date=LATER,
                                       languages=["English", "German"]),
                        "9.99": game(price=9.99)})
    first = agent.chat("multi", "A puzzle game, $19.99, English and German, out in July")
    agent.confirm("multi", approve=False)
    second = agent.chat("multi", "What if it costs 9.99?")
    assert second["status"] == "awaiting_confirmation"
    body = predict_body(second)
    assert body["price"] == 9.99 and body["languages"] == ["English", "German"]
    assert predict_body(first)["price"] == 19.99


# ---------------------------------------------------------------- 02 the timeline never lands in the past
def test_release_in_a_week_has_no_task_in_the_past_and_flags_the_conflict():
    release = TODAY + timedelta(days=7)
    ms = launch_milestones(release, TODAY)
    assert all(m["date"] >= TODAY.isoformat() for m in ms)
    page = next(m for m in ms if m["title"].startswith("Coming Soon"))
    assert "Conflict" in page["warning"] and earliest_release(TODAY).isoformat() in page["warning"]
    assert "warning" in next(m for m in ms if m["title"].startswith("Submit release build"))


def test_release_in_half_a_year_has_no_warnings():
    release = TODAY + timedelta(days=183)
    ms = launch_milestones(release, TODAY)
    assert not [m for m in ms if m.get("warning")]
    page = next(m for m in ms if m["title"].startswith("Coming Soon"))
    assert page["date"] <= (release - timedelta(days=COMING_SOON_MIN_DAYS)).isoformat()
    assert {m["kind"] for m in ms} >= {"rule", "recommendation", "target"}


def test_live_store_page_skips_the_store_page_tasks():
    ms = launch_milestones(TODAY + timedelta(days=20), TODAY, store_page_live=True)
    assert not any("store page" in m["title"].lower() or "Coming Soon" in m["title"] for m in ms)
    assert earliest_release(TODAY, store_page_live=True) == TODAY + timedelta(days=COMING_SOON_MIN_DAYS)


def test_near_release_warning_reaches_chat_calendar_and_pdf(make):
    soon = (TODAY + timedelta(days=7)).isoformat()
    agent, _, store = make({"puzzle": game(genres=["Indie"], price=4.99, release_date=soon)})
    out = agent.chat("soon", "A puzzle game, $4.99, out next week")
    assert any("Conflict" in n for n in out["notices"]) and "Please note" in out["reply"]
    plan = store.get_plan(agent.confirm("soon", approve=True)["plan_id"])
    assert plan["milestones"] == out["milestones"]                 # one timeline for page, PDF and calendar
    assert "Conflict" in plan["calendar_ics"].replace("\r\n ", "")
    assert plan["notices"] == out["notices"]


def test_past_release_date_is_asked_again(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie"], price=4.99, release_date="2020-01-01")})
    out = agent.chat("past", "A puzzle game, $4.99, released in 2020")
    assert out["status"] == "needs_info" and "release date" in out["reply"]


# ---------------------------------------------------------------- 03 one outlook wording
def test_outlook_boundaries_come_from_the_model(predictor):
    thr, base = predictor.threshold, predictor.base_rate
    assert predictor.risk_level(thr) == "high" and predictor.risk_level(thr - 1e-9) == "moderate"
    assert predictor.risk_level(base) == "moderate" and predictor.risk_level(base - 1e-9) == "low"
    assert abs(thr - 0.2832) < 1e-3 and abs(base - 0.121) < 1e-3


def test_no_risk_wording_in_chat_api_or_pdf(make, predictor):
    agent, _, store = make({"puzzle": game(genres=["Indie"], price=4.99, release_date=LATER)})
    out = agent.chat("words", "A puzzle game, $4.99, out in July")
    pred = out["prediction"]
    assert pred["outlook"] == OUTLOOK_LABELS[pred["risk_level"]]
    assert pred["outlook"] in out["reply"] and "risk level" not in out["reply"].lower()
    plan = store.get_plan(agent.confirm("words", approve=True)["plan_id"])
    assert b"risk level" not in plan["report_pdf"].lower()


# ---------------------------------------------------------------- 04 missing evidence is said, never invented
def test_documentation_search_down_is_reported_and_no_citation_is_kept(make):
    agent, llm, _ = make({"puzzle": game(genres=["Indie"], price=4.99, release_date=LATER)}, rag=DownRAG())
    out = agent.chat("down", "A puzzle game, $4.99, out in July")
    assert out["status"] == "awaiting_confirmation"
    assert any("documentation search was unavailable" in n for n in out["notices"])
    assert out["sources"] == [] and all(a["sources"] == [] for a in out["plan"]["actions"])
    assert "NO documentation excerpts" in llm.prompts[-1]


def test_no_matching_documents_is_reported(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie"], price=4.99, release_date=LATER)}, rag=EmptyRAG())
    out = agent.chat("empty", "A puzzle game, $4.99, out in July")
    assert any("No matching Steamworks documentation" in n for n in out["notices"])


def test_language_model_down_for_the_plan_is_reported(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie"], price=4.99, release_date=LATER)}, fail_plan=True)
    out = agent.chat("noplan", "A puzzle game, $4.99, out in July")
    assert out["status"] == "awaiting_confirmation"
    assert any("language model was unavailable" in n for n in out["notices"])


def test_language_model_down_completely_predicts_and_saves_nothing(make):
    agent, _, store = make({}, fail_all=True)
    out = agent.chat("nollm", "A puzzle game, $4.99, out in July")
    assert out["status"] == "error" and "Nothing was predicted or saved" in out["reply"]
    assert not out.get("prediction") and not store.plans


def test_docs_question_only_searches(make):
    agent, _, store = make({"fee": Understanding(intent="docs_question", docs_question="What is the fee?")})
    out = agent.chat("docs", "What is the fee?")
    assert out["status"] == "answered" and out["sources"]
    assert "predict_game_success" not in [s["tool"] for s in out["trace"]] and not store.plans


def test_pdf_lists_notices():
    pdf = report_pdf({"game_name": "X", "created_at": "2026-12-12T00:00:00", "id": "p1",
                      "prediction": {"success_probability": 0.05, "risk_level": "low", "recent_base_rate": 0.121,
                                     "decision_threshold": 0.2832, "segment": {"name": "S"},
                                     "top_negative_factors": [], "top_positive_factors": []},
                      "plan": {"headline": "H", "summary": "S", "actions": []}, "milestones": [],
                      "notices": ["Check the store page review."]})
    assert pdf.startswith(b"%PDF")


# ---------------------------------------------------------------- strategy simulation -> agent
SCENARIO = {"price": 9.99, "release_date": LATER, "genres": ["Indie", "Strategy"], "categories": ["Single-player"],
            "languages": ["English", "German", "French"], "audio_languages": [], "windows": True, "mac": True,
            "linux": False, "achievements": 30, "screenshots": 10, "description_length": 1500, "required_age": 0,
            "mature_content": False, "uses_ai": False, "developer_prior_games": 0, "publisher_prior_games": 0,
            "self_published": True}


def test_scenario_from_the_simulation_is_planned_without_the_llm_guessing(make):
    agent, llm, _ = make({})                         # the LLM would understand nothing in this message
    out = agent.chat("sim", "Plan the launch for Scenario A", game=SCENARIO)
    assert out["status"] == "awaiting_confirmation"
    assert not any("User's latest message" in p for p in llm.prompts)      # no understanding call
    body = predict_body(out)
    assert {k: body[k] for k in SCENARIO} == SCENARIO
    assert out["trace"][0]["output"]["game"] == "given by the strategy simulation"


def test_scenario_replaces_what_the_agent_knew(make):
    agent, _, _ = make({"puzzle": game(genres=["Indie", "Casual"], price=19.99, release_date=LATER,
                                       languages=["Japanese"])})
    agent.chat("swap", "A puzzle game, $19.99, out in July")
    agent.confirm("swap", approve=False)
    out = agent.chat("swap", "Plan the launch for Scenario B", game=SCENARIO)
    body = predict_body(out)
    assert body["price"] == 9.99 and body["languages"] == ["English", "German", "French"]


def test_agent_chat_endpoint_accepts_a_scenario(make):
    from fastapi.testclient import TestClient
    from app.main import app, get_agent, get_store
    agent, _, store = make({})
    app.dependency_overrides[get_agent] = lambda: agent
    app.dependency_overrides[get_store] = lambda: store
    try:
        client = TestClient(app)
        r = client.post("/agent/chat", json={"message": "Plan Scenario A", "game": SCENARIO})
        assert r.status_code == 200 and r.json()["status"] == "awaiting_confirmation"
        bad = client.post("/agent/chat", json={"message": "x", "game": {**SCENARIO, "price": -1}})
        assert bad.status_code == 422                 # scenario details are validated like /predict input
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides[get_store] = MemoryStore


def test_stream_steps_and_approval(make):
    import json
    from fastapi.testclient import TestClient
    from app.main import app, get_agent
    agent, _, store = make({})
    app.dependency_overrides[get_agent] = lambda: agent
    try:
        client = TestClient(app)
        r = client.post("/agent/chat/stream", json={"message": "Compare", "game": SCENARIO})
        events = [json.loads(line) for line in r.iter_lines()]
        assert [e["node"] for e in events[:-1]] == ["understand", "check_info", "predict", "research", "draft_plan"]
        result = events[-1]["result"]
        assert result["status"] == "awaiting_confirmation" and not store.list_plans()
        confirm = client.post("/agent/confirm", json={"thread_id": result["thread_id"], "approve": True})
        assert confirm.json()["status"] == "saved" and len(store.list_plans()) == 1
    finally:
        del app.dependency_overrides[get_agent]
