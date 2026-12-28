"""Offline tests of the RAG wiring: real chunking + real Haystack in-memory vector store and retriever,
with a deterministic bag-of-words "embedder" and a fake LLM instead of the Gemini API.

Run from the backend folder:  python -m pytest tests -q
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re

import pytest
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore

from app.rag.chunking import chunk_corpus
from app.rag.pipeline import RAGService, Source, verified_answer, UNVERIFIED

DIM = 512


def bow_vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeQueryEmbedder:
    def run(self, text):
        return {"embedding": bow_vector(text)}


class FakeGenerator:
    """Return scripted responses, recording calls to check retry behaviour."""
    def __init__(self, *replies):
        self.responses, self.calls = iter(replies), 0

    def run(self, messages):
        self.calls += 1
        self.last_messages = messages
        return {"replies": [ChatMessage.from_assistant(next(self.responses))]}


@pytest.fixture(scope="module")
def store():
    docs = [dataclasses.replace(d, embedding=bow_vector(d.content)) for d in chunk_corpus()]
    s = InMemoryDocumentStore(embedding_similarity_function="cosine")
    s.write_documents(docs)
    return s


def make_service(store, generator):
    return RAGService(FakeQueryEmbedder(), InMemoryEmbeddingRetriever(document_store=store), generator, top_k=5)


def test_retrieval_finds_relevant_page(store):
    sources = make_service(store, FakeGenerator()).retrieve("How many currencies does Steam pricing support?")
    assert len(sources) == 5
    assert any(s.title == "Pricing" for s in sources)
    assert [s.number for s in sources] == [1, 2, 3, 4, 5]


def test_category_filter(store):
    sources = make_service(store, FakeGenerator()).retrieve("discount rules", category="pricing")
    assert sources and all(s.url for s in sources)


def test_answer_with_citations(store):
    question = "How many currencies does Steam pricing support?"
    source = make_service(store, FakeGenerator()).retrieve(question)[0]
    quote = " ".join(source.content.split()[5:18])
    claim = {"text": "See the pricing guidance.", "source": 1, "quote": quote}
    gen = FakeGenerator("Uncited draft", json.dumps({"claims": [claim]}))
    result = make_service(store, gen).ask(question)
    assert not result.refused and gen.calls == 2
    assert result.answer.endswith("[1]") and result.cited[0].url == source.url
    assert quote in result.cited[0].as_dict()["excerpt"]


def test_refusal(store):
    gen = FakeGenerator('{"claims":[]}')
    result = make_service(store, gen).ask("What is the capital of France?")
    assert result.refused and not result.cited and gen.calls == 1


def test_unverified_draft_is_not_shown(store):
    gen = FakeGenerator("no evidence", "uncited again")
    result = make_service(store, gen).ask("pricing")
    assert result.refused and result.answer == UNVERIFIED and not result.cited
    assert result.retrieved and gen.calls == 2


@pytest.mark.parametrize("bad", [{"source": 2}, {"source": True}, {"quote": "a completely invented passage"},
                                  {"text": "Claim [99]"}, {"quote": ""}])
def test_invalid_claim_rejects_entire_answer(bad):
    source = Source(1, "Test", "Rules", "https://example.org", 1, "A real passage about pricing")
    good = {"text": "Pricing.", "source": 1, "quote": source.content}
    reply = json.dumps({"claims": [good, {**good, **bad}]})
    assert verified_answer("pricing", reply, [source]) is None


def test_multiple_claims_with_late_evidence():
    passage = "This evidence appears much later in the document."
    first = Source(1, "First", "Rules", "https://example.org/1", 1, "prefix " * 100 + passage)
    second = Source(2, "Second", "Rules", "https://example.org/2", 1, "A different rule applies here.")
    claims = [{"text": "Second rule.", "source": 2, "quote": second.content},
              {"text": "First rule.", "source": 1, "quote": passage.replace(" ", "  ")}]
    answer = verified_answer("rules", json.dumps({"claims": claims}), [first, second])
    assert answer.answer == "Second rule. [2] First rule. [1]"
    assert [s.url for s in answer.cited] == [second.url, first.url]
    assert passage in answer.cited[1].as_dict()["excerpt"]
    assert answer.retrieved[0].content.startswith("prefix")
