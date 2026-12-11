"""Offline tests of the RAG wiring: real chunking + real Haystack in-memory vector store and retriever,
with a deterministic bag-of-words "embedder" and a fake LLM instead of the Gemini API.

Run from the backend folder:  python -m pytest tests -q
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import re

import pytest
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore

from app.rag.chunking import chunk_corpus
from app.rag.pipeline import REFUSAL_TOKEN, RAGService, extract_citations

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
    """Cites source [1] unless told to refuse; records the prompt it received."""
    def __init__(self, reply="Steam supports pricing in many currencies [1]."):
        self.reply, self.last_messages = reply, None

    def run(self, messages):
        self.last_messages = messages
        return {"replies": [ChatMessage.from_assistant(self.reply)]}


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
    gen = FakeGenerator()
    result = make_service(store, gen).ask("How many currencies does Steam pricing support?")
    assert not result.refused
    assert [s.number for s in result.cited] == [1]
    prompt = gen.last_messages[-1].text
    assert "[1]" in prompt and "Question:" in prompt


def test_refusal(store):
    result = make_service(store, FakeGenerator(REFUSAL_TOKEN)).ask("What is the capital of France?")
    assert result.refused and not result.cited


def test_extract_citations():
    assert extract_citations("A [2]. B [1, 3]. C [9]. D [2]", 5) == [2, 1, 3]
