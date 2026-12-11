"""Chunk the document collection, embed the chunks with Gemini and load them into MongoDB.

Usage (from the backend folder):
    python -m scripts.build_index                      # default chunk size from settings
    python -m scripts.build_index --chunk-words 200 --overlap 30
    python -m scripts.build_index --all                # the three configurations compared in the evaluation

Embeddings are cached in backend/outputs/embedding_cache.json (keyed by model, dimension and chunk text),
so rebuilding an index does not call the API again for unchanged chunks.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

from haystack.document_stores.types import DuplicatePolicy

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.config import collection_name, settings  # noqa: E402
from app.rag.chunking import chunk_corpus  # noqa: E402
from app.rag.embedding import document_embedder  # noqa: E402
from app.rag.store import ensure_collection_and_index, get_document_store  # noqa: E402

CACHE_FILE = BACKEND / "outputs" / "embedding_cache.json"
BATCH, PAUSE = 45, 31
CONFIGS = [(350, 50), (200, 30), (500, 75)]  # default first


def cache_key(text: str) -> str:
    return hashlib.sha256(f"{settings.embed_model}|{settings.embed_dim}|{text}".encode()).hexdigest()


def embed_with_cache(docs):
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    todo = [d for d in docs if cache_key(d.content) not in cache]
    # Free tier: 100 embedded texts per minute -> send batches of BATCH texts, at most one batch per
    # PAUSE seconds, save the cache after every batch and wait for the next minute on a 429 error.
    embedder = document_embedder(batch_size=BATCH, progress_bar=False)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        for attempt in range(5):
            try:
                embedded = embedder.run(documents=batch)["documents"]
                break
            except Exception as exc:  # rate limit or temporary server error
                if attempt == 4:
                    raise
                print(f"  waiting 65 s ({str(exc)[:60]})")
                time.sleep(65)
        for d in embedded:
            cache[cache_key(d.content)] = d.embedding
        CACHE_FILE.write_text(json.dumps(cache))
        print(f"  embedded {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)
        if start + BATCH < len(todo):
            time.sleep(PAUSE)
    docs = [dataclasses.replace(d, embedding=cache[cache_key(d.content)]) for d in docs]
    print(f"  embeddings: {len(docs) - len(todo)} from cache, {len(todo)} new API calls")
    return docs


def build(chunk_words: int, overlap: int) -> None:
    name = collection_name(chunk_words, overlap)
    print(f"[{name}] chunking ...")
    docs = chunk_corpus(chunk_words=chunk_words, overlap_words=overlap)
    docs = embed_with_cache(docs)
    ensure_collection_and_index(name)
    store = get_document_store(name)
    store.delete_all_documents()
    written = store.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)
    print(f"  wrote {written} chunks to {settings.mongodb_db}.{name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-words", type=int, default=settings.chunk_words)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--all", action="store_true", help="build all chunking configurations")
    args = parser.parse_args()
    if not settings.has_gemini_key:
        sys.exit("GEMINI_API_KEY is not set (put it in the project's .env file)")
    for words, overlap in (CONFIGS if args.all else [(args.chunk_words, args.overlap)]):
        build(words, overlap)


if __name__ == "__main__":
    main()
