"""Recompute the original baseline, matched control and current index locally."""
import argparse
import json
from statistics import mean

from qdrant_client import QdrantClient

from eval import EXPERIMENTS
from eval.studies.chunk_grid import CachedMPNet, character_corpus, references, score
from eval.studies.contextual import build_store
from pdf.chunks import chunk_documents, corpus, metadata_prefix
from pdf.retrieval_config import TOP_K


def summarize(rows):
    return dict(n=len(rows), **{key: mean(row[key] for row in rows) for key in rows[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Score only the held-out test set in a separate report.")
    args = parser.parse_args()
    from llm.config import dense_embeddings, sparse_embeddings

    dense = CachedMPNet(dense_embeddings)
    sections = corpus()
    names = ("test",) if args.test else ("dev", "validation")
    splits = {name: list(references(sections, name)) for name in names}

    old, parents = character_corpus(sections)

    results = {}
    for name, docs, pairs, k, cutoff in [
        ("baseline", old, parents, 3, 0.3),
        ("control", old, parents, TOP_K, None),
        ("final", *chunk_documents(tokenizer=dense.tokenizer), TOP_K, None),
    ]:
        labels = [""] * len(docs) if name == "baseline" else list(map(metadata_prefix, docs))
        result = results[name] = dict(k=k, cutoff=cutoff, children=len(docs), parents=len(pairs))
        lookup = dict(pairs)
        client = QdrantClient(":memory:")
        try:
            store = build_store(client, name, docs, labels, dense, sparse_embeddings)
            for split, questions in splits.items():
                rows = []
                for kind, query, evidence in questions:
                    hits = store.similarity_search(query, k=k, score_threshold=cutoff)
                    rows.append((kind, score(hits, evidence, lookup, dense.length)))
                result[split] = summarize([row for _, row in rows])
                print(name, split, result[split], flush=True)
                if args.test:
                    result[split]["questions"] = [
                        dict(csv_row=i, question_type=kind, **row)
                        for i, (kind, row) in enumerate(rows, start=2)
                    ]
                result[split]["by_type"] = {
                    kind: summarize([row for t, row in rows if t == kind])
                    for kind in sorted({t for t, _ in rows})
                }
        finally:
            client.close()
    EXPERIMENTS.mkdir(exist_ok=True)
    filename = "test-comparison.json" if args.test else "baseline-comparison.json"
    (EXPERIMENTS / filename).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
