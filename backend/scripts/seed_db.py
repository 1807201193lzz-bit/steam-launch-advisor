"""Load the documentation chunks and their embeddings into MongoDB (run at container start).

The Docker Compose setup ships its own MongoDB (mongodb/mongodb-atlas-local, which supports vector
search). On first start the collection is empty, so this script inserts the pre-computed chunks from
backend/seed/ and creates the vector search index. The embeddings were computed once with Gemini
(scripts/build_index.py), so seeding needs no API calls and no quota.
If the collection already holds the documents (e.g. MongoDB Atlas, or a restart), nothing happens.

Run from the backend folder:  python -m scripts.seed_db
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

from pymongo import MongoClient
from pymongo.errors import PyMongoError

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.config import collection_name, settings  # noqa: E402
from app.rag.store import ensure_collection_and_index  # noqa: E402


def wait_for_mongo(client: MongoClient, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while True:
        try:
            client.admin.command("ping")
            return
        except PyMongoError:
            if time.time() > deadline:
                raise
            print("waiting for MongoDB ...", flush=True)
            time.sleep(3)


def main() -> None:
    name = collection_name(settings.chunk_words, settings.chunk_overlap)
    seed = BACKEND / "seed" / f"{name}.jsonl.gz"
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    wait_for_mongo(client)
    coll = client[settings.mongodb_db][name]
    with gzip.open(seed, "rt", encoding="utf-8") as fh:
        docs = [json.loads(line) for line in fh]
    existing = coll.count_documents({})
    if existing >= len(docs):
        print(f"[seed] {name}: {existing} documents already present, skipping insert", flush=True)
    else:
        coll.delete_many({})
        coll.insert_many(docs)
        print(f"[seed] {name}: inserted {len(docs)} chunks with embeddings", flush=True)
    print("[seed] waiting for the vector search index ...", flush=True)
    ensure_collection_and_index(name)
    print("[seed] vector search index is ready", flush=True)
    client.close()


if __name__ == "__main__":
    main()
