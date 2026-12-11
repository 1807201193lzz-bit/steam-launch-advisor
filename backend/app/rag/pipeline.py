"""Retrieval-augmented question answering over the Steamworks documentation, with citations.

Flow for one question
  1. embed the question (Gemini, task type RETRIEVAL_QUERY)
  2. retrieve the top-k most similar chunks from MongoDB ($vectorSearch, cosine similarity)
  3. number the chunks [1]..[k] and give them to the LLM with strict instructions:
     answer only from the sources, cite every claim as [n], and say NOT_IN_DOCUMENTS when the
     sources do not contain the answer
  4. parse which [n] the answer cites and return the answer together with the cited sources
     (page title, section, URL) so the user can check them

The components are passed in (dependency injection), so the same class runs against MongoDB + Gemini in
production and against an in-memory store with fake models in the offline tests.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from haystack import Document
from haystack.dataclasses import ChatMessage

REFUSAL_TOKEN = "NOT_IN_DOCUMENTS"
REFUSAL_MESSAGE = ("I could not find this in the Steamworks documentation I have access to, "
                   "so I can't answer it reliably.")

SYSTEM_PROMPT = f"""You are an assistant that answers questions about publishing games on Steam, using ONLY the
numbered Steamworks documentation excerpts provided by the user.

Rules:
- Base every statement on the excerpts. Do not use outside knowledge.
- After each sentence that uses an excerpt, cite it with its number in square brackets, e.g. [2] or [1][3].
- If the excerpts do not contain the information needed to answer, reply with exactly: {REFUSAL_TOKEN}
- Be concise: at most about 150 words, plain prose or a short list."""


@dataclass
class Source:
    number: int
    title: str
    section: str
    url: str
    score: float
    content: str

    def as_dict(self) -> dict[str, Any]:
        return {"number": self.number, "title": self.title, "section": self.section, "url": self.url,
                "score": round(self.score, 4), "excerpt": self.content[:300]}


@dataclass
class RAGAnswer:
    question: str
    answer: str
    refused: bool
    cited: list[Source] = field(default_factory=list)       # sources the answer actually cites
    retrieved: list[Source] = field(default_factory=list)   # everything given to the LLM

    def as_dict(self) -> dict[str, Any]:
        return {"question": self.question, "answer": self.answer, "refused": self.refused,
                "citations": [s.as_dict() for s in self.cited],
                "retrieved": [s.as_dict() for s in self.retrieved]}


def build_user_prompt(question: str, sources: list[Source]) -> str:
    blocks = [f"[{s.number}] {s.content}" for s in sources]
    return "Documentation excerpts:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"


def extract_citations(answer: str, n_sources: int) -> list[int]:
    """Numbers cited as [n] (also handles [1, 3]); ignores numbers that do not exist."""
    numbers: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for n in (int(x) for x in group.split(",")):
            if 1 <= n <= n_sources and n not in numbers:
                numbers.append(n)
    return numbers


class RAGService:
    def __init__(self, query_embedder, retriever, generator, top_k: int = 5, min_score: float | None = None):
        self.query_embedder = query_embedder
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.min_score = min_score  # optional: refuse without calling the LLM if even the best match is weak

    def retrieve(self, question: str, top_k: int | None = None, category: str | None = None) -> list[Source]:
        embedding = self.query_embedder.run(text=question)["embedding"]
        filters = {"field": "meta.category", "operator": "==", "value": category} if category else None
        docs: list[Document] = self.retriever.run(query_embedding=embedding, top_k=top_k or self.top_k,
                                                  filters=filters)["documents"]
        return [Source(number=i, title=d.meta.get("title", ""), section=d.meta.get("section", ""),
                       url=d.meta.get("url", ""), score=float(d.score or 0.0), content=d.content)
                for i, d in enumerate(docs, start=1)]

    def ask(self, question: str, top_k: int | None = None, category: str | None = None) -> RAGAnswer:
        sources = self.retrieve(question, top_k, category)
        if not sources or (self.min_score is not None and sources[0].score < self.min_score):
            return RAGAnswer(question, REFUSAL_MESSAGE, refused=True, retrieved=sources)
        messages = [ChatMessage.from_system(SYSTEM_PROMPT),
                    ChatMessage.from_user(build_user_prompt(question, sources))]
        reply = (self.generator.run(messages=messages)["replies"][0].text or "").strip()
        if REFUSAL_TOKEN in reply:
            return RAGAnswer(question, REFUSAL_MESSAGE, refused=True, retrieved=sources)
        cited_numbers = extract_citations(reply, len(sources))
        cited = [sources[n - 1] for n in cited_numbers]
        return RAGAnswer(question, reply, refused=False, cited=cited, retrieved=sources)


def build_rag_service(chunk_words: int | None = None, overlap: int | None = None,
                      top_k: int | None = None) -> RAGService:
    """Production wiring: Gemini embeddings + MongoDB vector search + Gemini chat model."""
    from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator
    from haystack_integrations.components.retrievers.mongodb_atlas import MongoDBAtlasEmbeddingRetriever

    from app.config import collection_name, settings
    from app.rag.embedding import query_embedder
    from app.rag.store import get_document_store

    store = get_document_store(collection_name(chunk_words or settings.chunk_words,
                                               overlap or settings.chunk_overlap))
    generator = GoogleGenAIChatGenerator(model=settings.chat_model, generation_kwargs={"temperature": 0.1})
    return RAGService(query_embedder(), MongoDBAtlasEmbeddingRetriever(document_store=store), generator,
                      top_k=top_k or settings.top_k)
