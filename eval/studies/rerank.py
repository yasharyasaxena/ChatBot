"""Compare local cross-encoders on a shared pool of retrieved documents."""
import asyncio
from functools import lru_cache


MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge": "BAAI/bge-reranker-base",
}


@lru_cache(maxsize=2)
def encoder(name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(MODELS[name])


def reorder(name, query, docs):
    if name == "none" or len(docs) < 2:
        return docs
    ranked = encoder(name).rank(query, [doc.page_content for doc in docs], batch_size=8)
    return [docs[item["corpus_id"]] for item in ranked]


def candidate_search(fetch, pool_size):
    """Cache each query once within one mode and threshold comparison."""
    pools = {}
    rankings = {}

    async def search(query, limit, reranker, score_threshold=None):
        key = (query, score_threshold)
        if key not in pools:
            pools[key] = await fetch(query, pool_size, score_threshold)
        if (key, reranker) not in rankings:
            rankings[key, reranker] = await asyncio.to_thread(reorder, reranker, query, pools[key])
        return rankings[key, reranker][:limit]

    return search
