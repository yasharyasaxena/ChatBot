"""Tune local metadata retrieval on development, then evaluate a frozen choice."""
import asyncio
import json
from eval import RUNS

from eval.studies.contextual import CACHE, build_store, metadata_prefix
from eval.retrieval import evaluate
from pdf.legacy_chunks import chunk_documents

KS = (3, 5, 7, 10, 15, 20, 25, 30)
CUTOFFS = (None, .05, .1, .15, .2, .25, .3, .35, .4)


async def sweep(store, originals, split, settings):
    path = f"testset200.{split}.csv"
    cache = {}
    results = []

    def search(query, limit, score_threshold=None):
        key = (query, limit)
        if key not in cache:
            cache[key] = store.similarity_search_with_score(query, k=limit)
        return [originals[d.metadata["child_id"]] for d, score in cache[key]
                if score_threshold is None or score >= score_threshold]

    for k, cutoff in settings:
        result = (await evaluate(search, [path], k, threshold=cutoff))[path]
        if result["errors"] or result["metrics"][f"parent_recall@{k}"]["count"] != result["questions"]:
            raise RuntimeError("Incomplete retrieval run")
        metrics = {m.split("@")[0]: v["mean"] for m, v in result["metrics"].items()}
        full = sum(d["scores"][f"parent_recall@{k}"] == 1 for d in result["details"])
        results.append(dict(k=k, threshold=cutoff, questions=result["questions"], complete=full,
                            **result["averages"], **metrics))
        if split == "validation":
            results[-1]["details"] = result["details"]
    return results


def select(rows):
    floor = max(r["parent_recall"] for r in rows) - .01
    return min((r for r in rows if r["parent_recall"] >= floor - 1e-10),
               key=lambda r: (r["unique_parents"], -r["parent_recall"], -r["child_recall"], r["k"]))


async def main():
    from qdrant_client import QdrantClient
    from llm.config import dense_embeddings, sparse_embeddings
    docs, _ = chunk_documents()
    originals = {d.metadata["child_id"]: d for d in docs}
    client = QdrantClient(path=str(CACHE / "qdrant"))
    try:
        store = build_store(client, "metadata", docs, list(map(metadata_prefix, docs)),
                            dense_embeddings, sparse_embeddings)
        dev = await sweep(store, originals, "dev", [(k,t) for k in KS for t in CUTOFFS])
        choice = select(dev)
        print(choice, flush=True)
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "metadata-grid.json").write_text(json.dumps(dict(selected=choice, runs=dev), indent=2))
        settings = list(dict.fromkeys([(choice["k"], choice["threshold"]), (20, None)]))
        validation = await sweep(store, originals, "validation", settings)
        baseline = build_store(client, "baseline", docs, [""]*len(docs), dense_embeddings, sparse_embeddings)
        control = await sweep(baseline, originals, "validation", settings)
        (RUNS / "metadata-validation.json").write_text(json.dumps(
            dict(metadata=validation, baseline=control), indent=2), encoding="utf8")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
