"""Compare MPNet-token child sizes against fixed parent labels on development."""
import json
from statistics import mean

from eval.studies.contextual import CACHE, build_store, metadata_prefix, index_texts
from eval.references import read, values
from eval.retrieval import metrics
from eval import RUNS
from pdf.legacy_chunks import chunk_documents
from pdf.chunks import token_chunks


def main():
    from qdrant_client import QdrantClient
    from llm.config import dense_embeddings, sparse_embeddings
    encoder = dense_embeddings._client
    tokenizer = encoder.tokenizer
    docs, parents = chunk_documents()
    rows = read("testset200.dev.csv")
    client = QdrantClient(path=str(CACHE / "qdrant"))
    report = {}
    RUNS.mkdir(parents=True, exist_ok=True)
    try:
        for size, overlap in ((0, 0), (128, 25), (256, 50)):
            children = token_chunks(parents, tokenizer, size, overlap) if size else docs
            labels = list(map(metadata_prefix, children))
            def counts(texts):
                lengths = [len(tokenizer.encode(t, truncation=False)) for t in texts]
                return dict(max=max(lengths), mean=mean(lengths),
                            truncated=sum(n > encoder.max_seq_length for n in lengths))
            variant = f"mpnet_{size}_{overlap}" if size else "metadata"
            result = dict(children=len(children), budget=encoder.max_seq_length,
                          raw=counts([d.page_content for d in children]),
                          enriched=counts(index_texts(children, labels)))
            print(variant, result, flush=True)
            store = build_store(client, variant, children, labels, dense_embeddings, sparse_embeddings)
            cases = [("dev", 20), ("dev", 25)]
            if size == 128:
                cases.append(("validation", 25))
            for split, k in cases:
                cases_rows = rows if split == "dev" else read("testset200.validation.csv")
                scores = []
                for row in cases_rows:
                    hits = store.similarity_search(row["user_input"], k=k)
                    ids = [d.metadata["parent_id"] for d in hits]
                    score = metrics(values(row["reference_parent_ids"]), ids, k)
                    scores.append(dict(**score, unique_parents=len(set(ids))))
                field = str(k) if split == "dev" else f"validation_{k}"
                result[field] = {m: mean(s[m] for s in scores) for m in scores[0]}
                result[field]["complete"] = sum(s["recall"] == 1 for s in scores)
                result[field]["questions"] = len(scores)
            report[variant] = result
            (RUNS / "token-chunks.json").write_text(json.dumps(report, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
