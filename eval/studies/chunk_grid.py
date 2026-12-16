"""Compare token boundaries by source spans instead of positional chunk IDs."""
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from eval import RUNS
from statistics import mean

from pdf.chunks import compact, corpus, make_parents
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from eval.studies.contextual import build_store, index_texts, metadata_prefix
from eval.references import read, values
from pdf.legacy_chunks import chunk_documents
from pdf.chunks import token_chunks

CACHE = Path(".eval-cache/chunk-grid")


def spans(text, fragment):
    small = compact(fragment)
    if not small:
        raise ValueError("Empty evidence")
    pos = text.find(small)
    if pos < 0:
        raise ValueError(f"Missing source span {small[:40]}")
    while pos >= 0:
        yield pos, pos+len(small)
        pos = text.find(small, pos+1)


def references(sections, split):
    texts = {s: "".join(compact(d.page_content) for d in docs) for s,docs in sections.items()}
    for row in read(f"testset200.{split}.csv"):
        evidence = []
        for pid, passage in zip(values(row["reference_parent_ids"]), values(row["reference_contexts"]), strict=True):
            src = pid.rsplit("_parent_",1)[0]+".pdf"
            evidence.append((src, list(spans(texts[src], passage))))
        yield row["question_type"], row["user_input"], evidence


class CachedMPNet(Embeddings):
    def __init__(self, model):
        self.model = model
        self.tokenizer = model._client.tokenizer
        self.model_name = model.model_name
        self.vectors = {}
        CACHE.mkdir(parents=True, exist_ok=True)

    @lru_cache(None)
    def length(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    @lru_cache(None)
    def embed_query(self, text):
        return self.model.embed_query(text)

    def embed_documents(self, texts):
        import numpy as np
        pending = {}
        for t in dict.fromkeys(texts):
            if t in self.vectors:
                continue
            path = CACHE / (hashlib.sha256((self.model_name+t).encode()).hexdigest()+".npy")
            if path.exists():
                self.vectors[t] = np.load(path).tolist()
            else:
                pending[t] = path
        if pending:
            for t,v in zip(pending,self.model.embed_documents(list(pending)),strict=True):
                self.vectors[t] = v
                np.save(pending[t],np.asarray(v,dtype="float32"))
        return [self.vectors[t] for t in texts]


def covered(intervals, a, b):
    for lo,hi in sorted(intervals):
        if lo>a:
            return False
        a = max(a,hi)
        if a>=b:
            return True
    return False


def score(hits, evidence, parents, length):
    selected = list(dict.fromkeys(d.metadata["parent_id"] for d in hits))
    intervals = defaultdict(list)
    budget = 0
    for pid in selected:
        parent = parents[pid]
        m = parent.metadata
        intervals[m["source"]].append((m["start"],m["end"]))
        budget += length(parent.page_content)
    found = [any(covered(intervals[src],a,b) for a,b in options) for src,options in evidence]
    return dict(recall=mean(found), complete=int(all(found)), hit=int(any(found)),
                parents=len(selected), tokens=budget)


def character_corpus(sections):
    old, parents = chunk_documents()
    for _, doc in parents:
        full = "".join(compact(p.page_content) for p in sections[doc.metadata["source"]])
        start, end = next(spans(full, doc.page_content))
        doc.metadata.update(start=start, end=end)
    return old, parents


def main():
    from llm.config import dense_embeddings, sparse_embeddings
    dense = CachedMPNet(dense_embeddings)
    length = dense.length
    sections = corpus()
    dev = list(references(sections,"dev"))
    print("Mapped",len(dev),"development questions",flush=True)
    old_docs, old_parents = character_corpus(sections)

    def evaluate(params, rows):
        if params:
            minimum,maximum,po,size,co = params
            pairs = make_parents(sections,length,minimum,maximum,po)
            docs = token_chunks(pairs, dense.tokenizer, size, co)
        else:
            pairs,docs = old_parents,old_docs
        labels = list(map(metadata_prefix,docs))
        texts = index_texts(docs,labels)
        peak = max(length(t)+2 for t in texts)
        dense.embed_documents(sorted(set(texts),key=lambda t:(length(t),t)))
        client = QdrantClient(":memory:")
        try:
            store = build_store(client,"grid",docs,labels,dense,sparse_embeddings)
            parents = dict(pairs)
            scores = [score(store.similarity_search(q,k=25),e,parents,length) for _,q,e in rows]
        finally:
            client.close()
        return dict(params=params, peak=peak, chunks=len(docs), questions=len(scores),
                    **{m:mean(s[m] for s in scores) for m in scores[0]})

    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS/"chunk-grid.json"
    results = dict(dev_baseline=evaluate(None,dev),runs=[])
    for params in product([128,256],[256,512,768],[0,25,50],[128,256],[0,25,50]):
        run = evaluate(params,dev)
        results["runs"].append(run)
        print(len(results["runs"]),params,run["recall"],run["tokens"],flush=True)
        path.write_text(json.dumps(results,indent=2))
    valid = [r for r in results["runs"] if r["peak"] <= dense_embeddings._client.max_seq_length]
    floor = max(r["recall"] for r in valid)-.01
    best = min((r for r in valid if r["recall"]>=floor-1e-9),key=lambda r:(r["tokens"],-r["recall"]))
    results["selected"] = best
    validation = list(references(sections,"validation"))
    results["validation"] = [evaluate(p,validation) for p in (None,best["params"])]
    path.write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
