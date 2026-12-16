"""Benchmark a ranked retrieval tool against one or more RAGAS CSVs."""
import argparse
import asyncio
import importlib
import inspect
import json
import math
from collections import defaultdict
from functools import lru_cache, partial
from pdf.retrieval_config import TOP_K, MODE
from eval.studies.rerank import MODELS, candidate_search
from pathlib import Path
from eval import RUNS
from statistics import mean

from eval.references import annotate, dataset_path, key, read, values


def metrics(expected, ranked, k):
    relevant = set(expected)
    hits = relevant.intersection(ranked[:k])
    first = next((i for i, item in enumerate(ranked[:k], 1) if item in relevant), None)
    return {"precision": len(hits) / k, "recall": len(hits) / len(relevant),
            "hit_rate": float(bool(hits)), "mrr": 1 / first if first else 0.0}


async def retrieve(tool, query, k, threshold=None):
    args = {"query": query, "limit": k}
    if threshold is not None:
        args["score_threshold"] = threshold
    if getattr(tool, "response_format", None) == "content_and_artifact":
        message = await tool.ainvoke(dict(type="tool_call", id="eval", name=tool.name, args=args))
        if str(message.content).startswith("RETRIEVAL_ERROR:"):
            raise RuntimeError(message.content)
        result = message.artifact
    elif hasattr(tool, "ainvoke"):
        result = await tool.ainvoke(args)
    else:
        result = tool(**args)
        if inspect.isawaitable(result):
            result = await result
    if not isinstance(result, (list, tuple)):
        raise TypeError("Retriever must return ranked Documents or a tool artifact containing them")
    return result[:k]


def structured_judge(llm=None, cache_dir=None):
    if llm is None:
        from llm.config import llm
    from ragas.llms.base import InstructorBaseRagasLLM

    class StructuredJudge(InstructorBaseRagasLLM):
        """Use the project's configured chat model for RAGAS structured responses."""

        def generate(self, prompt, response_model):
            return llm.with_structured_output(response_model).invoke(prompt)

        async def agenerate(self, prompt, response_model):
            if cache_dir is None:
                return await llm.with_structured_output(response_model).ainvoke(prompt)
            import hashlib
            key = json.dumps([llm.model, response_model.model_json_schema(), prompt], sort_keys=True)
            path = cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            if path.exists():
                return response_model.model_validate_json(path.read_text(encoding="utf-8"))
            structured = llm.with_structured_output(response_model)
            try:
                result = await structured.ainvoke(prompt + "\nNever repeat a statement. Stop the JSON array "
                                                   "immediately after the last distinct claim in the reference.")
                if not getattr(result, "classifications", True):
                    raise ValueError("Missing classifications")
            except ValueError:
                result = await structured.ainvoke(prompt + "\nBe concise. Give one short reason per verdict. "
                                                   "Classify each reference claim only once.")
            if getattr(result, "classifications", True):
                cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(result.model_dump_json(), encoding="utf-8")
            return result

    return StructuredJudge()


def ragas_judge(llm=None, cache_dir=None):
    from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall

    model = structured_judge(llm, cache_dir)
    precision = ContextPrecisionWithReference(llm=model)
    recall = ContextRecall(llm=model)

    async def judge(row, docs):
        if not docs:
            return {"context_precision": 0., "context_recall": 0.}
        sample = dict(user_input=row["user_input"], reference=row["reference"],
                      retrieved_contexts=[d.page_content for d in docs])
        return {"context_precision": float((await precision.ascore(**sample)).value),
                "context_recall": float((await recall.ascore(**sample)).value)}
    return judge


@lru_cache(maxsize=1)
def token_passages():
    from llm.config import dense_embeddings
    from pdf.chunks import chunk_documents, compact
    docs, pairs = chunk_documents(tokenizer=dense_embeddings._client.tokenizer)
    passages = defaultdict(list)
    for level, items in (("child", docs), ("parent", [doc for _, doc in pairs])):
        for doc in items:
            passages[level, doc.metadata["source"]].append(
                (compact(doc.page_content), doc.metadata[f"{level}_id"]))
    return passages


def remap_references(contexts, parents, passages):
    from pdf.chunks import compact
    mapped = []
    for level in ("child", "parent"):
        ids = []
        for context, pid in zip(contexts, parents, strict=True):
            source = pid.rsplit("_parent_", 1)[0] + ".pdf" if pid else None
            fragment = compact(key(context))
            matches = [i for text, i in passages.get((level, source), ()) if fragment in text]
            ids.append(matches[0] if len(matches) == 1 else None)
        mapped.append(ids)
    return mapped


async def evaluate(tool, paths, k=TOP_K, judge=None, threshold=None):
    if k < 1:
        raise ValueError("k must be positive")
    chunks = None
    reports = {}
    for path in paths:
        rows = read(path)
        if "reference_child_ids" not in rows[0] or "reference_parent_ids" not in rows[0]:
            if chunks is None:
                from pdf.legacy_chunks import chunk_documents
                chunks, _ = chunk_documents()
            rows = annotate(rows, chunks)
        details = []
        totals = defaultdict(list)
        for row in rows:
            contexts = values(row["reference_contexts"])
            children = values(row["reference_child_ids"])
            parents = values(row["reference_parent_ids"])
            if not contexts or len(contexts) != len(children) or len(children) != len(parents):
                raise ValueError(f"{path}: each context needs a child and parent ID slot")
            # Pre-ID indexes can still match gold passages by exact text and parent.
            gold = {(key(t), p): c for t, p, c in zip(contexts, parents, children)}
            query = row["user_input"]
            record = dict(query=query, expected_children=children, expected_parents=parents)
            details.append(record)
            try:
                docs = await retrieve(tool, query, k, threshold)
                if (any("_parent_" in (p or "") for p in parents)
                        and any("_mpnet_" in (d.metadata.get("child_id") or "") for d in docs)):
                    children, parents = remap_references(contexts, parents, token_passages())
                    record.update(expected_children=children, expected_parents=parents)
                pids = [d.metadata["parent_id"] for d in docs]
                cids = [d.metadata.get("child_id") or gold.get((key(d.page_content), p))
                        for d, p in zip(docs, pids)]
            except Exception as exc:
                record["error"] = str(exc)
                continue
            record.update(retrieved_children=cids, retrieved_parents=pids,
                          returned_chunks=len(docs), unique_parents=len(set(pids) - {None}))
            scores = {}
            if docs and all(children):
                scores["child_precision_returned"] = len(set(children).intersection(cids)) / len(docs)
            for level, expected, ranked in (("child", children, cids), ("parent", parents, pids)):
                if all(expected):
                    scores.update({f"{level}_{name}@{k}": score
                                   for name, score in metrics(expected, ranked, k).items()})
            if judge:
                try:
                    judged = await judge(row, docs)
                    if not all(math.isfinite(v) for v in judged.values()):
                        raise ValueError("Non-finite judge score")
                    scores.update(judged)
                except Exception as exc:
                    record["judge_error"] = str(exc)
            record["scores"] = scores
            for name, score in scores.items():
                totals[name].append(score)
        successful = [r for r in details if "error" not in r]
        reports[str(path)] = {
            "questions": len(rows),
            "errors": sum("error" in r for r in details),
            "judge_errors": sum("judge_error" in r for r in details),
            "averages": {name: mean(r[name] for r in successful) if successful else None
                         for name in ("returned_chunks", "unique_parents")},
            "metrics": {name: {"mean": mean(scores), "count": len(scores)}
                        for name, scores in totals.items()},
            "details": details,
        }
    return reports


async def compare(tool, paths, ks, judge=None, thresholds=None, modes=None,
                  rerankers=None, candidates=30):
    runs = {}
    if rerankers and candidates < max(ks):
        raise ValueError("Candidate count must be at least the largest K")
    for mode in dict.fromkeys(modes or [None]):
        search = partial(tool, mode=mode) if mode else tool
        if rerankers:
            search = candidate_search(partial(retrieve, search), candidates)
        for k in dict.fromkeys(ks):
            for threshold in dict.fromkeys(thresholds or [None]):
                setting = f"k={k}" if mode or threshold is not None or rerankers else str(k)
                if mode:
                    setting += f",mode={mode}"
                if threshold is not None:
                    setting += f",threshold={threshold}"
                for name in dict.fromkeys(rerankers or [None]):
                    label = setting
                    ranked = search
                    if name:
                        label += f",candidates={candidates},reranker={name}"
                        ranked = partial(search, reranker=name)
                    runs[label] = await evaluate(ranked, paths, k, judge, threshold)
    return runs


async def compare_queries(tool, paths, ks, judge, thresholds, modes, rerankers, candidates, model):
    from eval.studies.decompose import QueryExperiment

    runs = {}
    plans = {}
    for mode in modes or [None]:
        source = partial(tool, mode=mode) if mode else tool
        experiment = QueryExperiment(model, partial(retrieve, source))
        experiment.plans = plans
        for strategy in ("original", "decomposed"):
            search = partial(experiment.search, split=strategy == "decomposed")
            results = await compare(search, paths, ks, judge, thresholds, None, rerankers, candidates)
            for setting, datasets in results.items():
                k, _, extra = setting.partition(",")
                label = f"k={k.removeprefix('k=')},mode={mode or 'custom'}"
                if extra:
                    label += "," + extra
                for dataset in datasets.values():
                    if strategy == "decomposed":
                        dataset["planner"] = getattr(model, "model", None) or getattr(model, "model_name", type(model).__name__)
                        for row in dataset["details"]:
                            row["subquestions"] = plans.get(row["query"])
                runs[f"{label},query={strategy}"] = datasets
    return runs


def main():
    from dotenv import load_dotenv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path,
                        default=[Path("testset.ids.csv"), Path("testset1.ids.csv")])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tool")
    source.add_argument("--mode", nargs="+", choices=["dense", "sparse", "hybrid"],
                        help="Compare Qdrant modes at the configured K, without a cutoff unless --threshold is supplied")
    parser.add_argument("--threshold", type=float, nargs="+", help="Score thresholds (defaults to the configured K)")
    parser.add_argument("--plot", action="store_true", help="Save SVG graphs beside the JSON report")
    parser.add_argument("--k", type=int, nargs="+")
    parser.add_argument("--ragas", action="store_true")
    parser.add_argument("--decompose", action="store_true", help="Compare original search with LLM subquestions")
    parser.add_argument("--planner", default="qwen2.5:3b", help="Local Ollama model for decomposition")
    parser.add_argument("--reranker", nargs="+", choices=["none", *MODELS])
    parser.add_argument("--candidates", type=int, help="Pool size before reranking (default 30)")
    parser.add_argument("--output", type=Path, default=RUNS / "retrieval-report.json")
    args = parser.parse_args()
    if (args.reranker or args.decompose) and not args.tool and not args.mode:
        args.mode = [MODE]
    args.k = args.k or [TOP_K]
    if args.candidates is not None and (not args.reranker or args.candidates < max(args.k)):
        parser.error("--candidates requires --reranker and must be at least the largest K")
    if args.reranker and args.candidates is None and max(args.k) > 30:
        parser.error("Set --candidates to at least the largest K")
    if args.threshold and not all(map(math.isfinite, args.threshold)):
        parser.error("Thresholds must be finite")
    if args.plot and args.output.suffix.lower() != ".json":
        parser.error("--plot requires a .json output path")
    if min(args.k) < 1:
        parser.error("All K values must be positive")
    if args.output.resolve() in {dataset_path(path).resolve() for path in args.files}:
        parser.error("Output must differ from the input files")
    load_dotenv()
    default_tool = "pdf.chunking:search_by_mode"
    module, name = (args.tool or default_tool).split(":")
    tool = getattr(importlib.import_module(module), name)
    options = (tool, args.files, args.k, ragas_judge() if args.ragas else None,
               args.threshold, args.mode, args.reranker, args.candidates or 30)
    if args.decompose:
        from langchain_ollama import ChatOllama
        planner = ChatOllama(model=args.planner, temperature=0, base_url="http://127.0.0.1:11434")
        runs = asyncio.run(compare_queries(*options, model=planner))
    else:
        runs = asyncio.run(compare(*options))
    report = next(iter(runs.values())) if len(runs) == 1 and not (args.threshold or args.mode or args.reranker) else runs
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.plot:
        from eval.plots import plot
        plot(runs, args.output)
    print("Dataset  Setting  AvgChunks  AvgParents  ReturnedPrecision  ChildRecall  ParentRecall  ParentHit  Errors  JudgeErrors")
    for label, results in runs.items():
        k = label.split(",")[0].removeprefix("k=")
        for path, result in results.items():
            averages = result["averages"]
            scores = [result["metrics"].get(f"{metric}@{k}", {}).get("mean")
                      for metric in ("child_recall", "parent_recall", "parent_hit_rate")]
            precision = result["metrics"].get("child_precision_returned", {}).get("mean")
            numbers = [averages["returned_chunks"], averages["unique_parents"], precision, *scores]
            print(path, label, *(f"{v:.3f}" if v is not None else "-" for v in numbers),
                  result["errors"], result["judge_errors"], sep="  ")
    print(f"Full report saved to {args.output}")
    if any(r["errors"] or r["judge_errors"] or not r["metrics"]
           for results in runs.values() for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
