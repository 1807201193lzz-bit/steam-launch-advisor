"""MongoDB vector store helpers.

Works the same on MongoDB Atlas (cloud) and on the `mongodb/mongodb-atlas-local` Docker image:
both support `$vectorSearch` with an Atlas Vector Search index.
"""
from __future__ import annotations

import time

from haystack.utils import Secret
from haystack_integrations.document_stores.mongodb_atlas import MongoDBAtlasDocumentStore
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from app.config import FULLTEXT_INDEX_NAME, VECTOR_INDEX_NAME, collection_name, settings


def vector_ready(client) -> bool:
    """Probe the index with an existing vector. An empty result is not a healthy search."""
    coll = client[settings.mongodb_db][collection_name(settings.chunk_words, settings.chunk_overlap)]
    sample = coll.find_one({}, {"embedding": 1})
    if not sample or len(sample.get("embedding", [])) != settings.embed_dim:
        return False
    return bool(list(coll.aggregate([
        {"$vectorSearch": {"index": VECTOR_INDEX_NAME, "path": "embedding",
                           "queryVector": sample["embedding"], "numCandidates": 20, "limit": 1}},
        {"$project": {"_id": 1}},
    ])))


def ensure_collection_and_index(collection: str, dim: int = settings.embed_dim, timeout_s: int = 180) -> None:
    """Create the collection and its vector search index if they do not exist yet, then wait until queryable."""
    client = MongoClient(settings.mongodb_uri)
    db = client[settings.mongodb_db]
    if collection not in db.list_collection_names():
        db.create_collection(collection)
    coll = db[collection]
    existing = {ix["name"]: ix for ix in coll.list_search_indexes()}
    if VECTOR_INDEX_NAME not in existing:
        coll.create_search_index(SearchIndexModel(
            name=VECTOR_INDEX_NAME, type="vectorSearch",
            definition={"fields": [
                {"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"},
                {"type": "filter", "path": "meta.category"},   # lets retrieval be restricted to one category
            ]},
        ))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        index = next((ix for ix in coll.list_search_indexes() if ix["name"] == VECTOR_INDEX_NAME), None)
        if index and index.get("queryable"):
            break
        time.sleep(3)
    else:
        raise TimeoutError(f"Vector index on '{collection}' not ready after {timeout_s}s")
    client.close()


def get_document_store(collection: str) -> MongoDBAtlasDocumentStore:
    return MongoDBAtlasDocumentStore(
        mongo_connection_string=Secret.from_env_var("MONGODB_URI"),
        database_name=settings.mongodb_db,
        collection_name=collection,
        vector_search_index=VECTOR_INDEX_NAME,
        full_text_search_index=FULLTEXT_INDEX_NAME,
    )
