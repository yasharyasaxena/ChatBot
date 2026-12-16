"""Index Markdown without deleting or mixing index generations."""
import argparse
import os
from functools import lru_cache
from uuid import NAMESPACE_URL, uuid5

from langchain_qdrant import QdrantVectorStore, RetrievalMode
from pymongo import MongoClient, ReplaceOne
from qdrant_client import models

from pdf.chunks import MARKDOWN_DIR, chunk_documents, indexed_documents
from pdf.retrieval_config import INDEX, MODE, SCORE_THRESHOLD, TOP_K
from qdrant.config import client, ensure_collection
from llm.config import dense_embeddings, sparse_embeddings


CHILD_COLLECTION = "pdf_child_chunks" + INDEX.suffix
PARENT_COLLECTION = "parent_chunks" + INDEX.suffix


@lru_cache
def database():
    return MongoClient(os.getenv("MONGODB_URI"))[os.getenv("MONGODB_DB", "chatbot_checkpoints")]


def get_parents():
    return database()[PARENT_COLLECTION]


@lru_cache
def get_vector_store(mode=MODE):
    name = CHILD_COLLECTION
    if not client.collection_exists(name):
        raise RuntimeError(f"Missing index {name}. Build it before searching.")
    return QdrantVectorStore(
        client=client, collection_name=name, embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings, retrieval_mode=RetrievalMode(mode),
        sparse_vector_name="sparse",
    )


async def search_by_mode(query: str, limit: int = TOP_K, mode: str = MODE,
                         score_threshold: float | None = SCORE_THRESHOLD):
    if limit < 1:
        raise ValueError("limit must be positive")
    hits = await get_vector_store(mode).asimilarity_search(
        query, k=limit, score_threshold=score_threshold)
    for doc in hits:
        doc.page_content = doc.metadata.pop("original_text", doc.page_content)
    return hits


def index_documents(markdown_dir=MARKDOWN_DIR):
    encoder = dense_embeddings._client
    children, pairs = chunk_documents(markdown_dir, tokenizer=encoder.tokenizer)
    payload = list(indexed_documents(children, encoder))
    if not payload:
        raise ValueError("No indexable Markdown documents")
    name = CHILD_COLLECTION
    ensure_collection(name, encoder.get_embedding_dimension())
    if "metadata.source" not in client.get_collection(name).payload_schema:
        client.create_payload_index(collection_name=name, field_name="metadata.source",
                                    field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
    store = get_vector_store()
    parents = get_parents()
    ids = [str(uuid5(NAMESPACE_URL, d.metadata["child_id"])) for d in children]
    parents.bulk_write([
        ReplaceOne({"_id": pid}, {"_id": pid, "page_content": doc.page_content,
                                "metadata": doc.metadata}, upsert=True)
        for pid, doc in pairs
    ])
    store.add_documents(payload, ids=ids)
    # Only retire stale points for the sources just indexed, after both writes succeed.
    sources = sorted({d.metadata["source"] for d in children})
    client.delete(collection_name=name, points_selector=models.Filter(
        must=[models.FieldCondition(key="metadata.source", match=models.MatchAny(any=sources))],
        must_not=[models.HasIdCondition(has_id=ids)]), wait=True)
    parents.delete_many({"metadata.source": {"$in": sources}, "_id": {"$nin": [pid for pid,_ in pairs]}})
    return children, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=MARKDOWN_DIR)
    args = parser.parse_args()
    docs, parents = index_documents(args.directory)
    print(f"Indexed {len(docs)} children and {len(parents)} parents in {INDEX.suffix}.")
