"""Evaluate the aggregated agent answer with RAGAS. Resume using the same output directory."""
import argparse
import asyncio
import csv
import json
import logging
import math
import os
import random
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from eval import RUNS
from eval.references import DATASETS, read


METRIC_NAMES = ("answer_correctness", "answer_relevancy", "faithfulness")


def metrics(judge_llm):
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, Faithfulness
    from eval.retrieval import structured_judge
    from llm.config import dense_embeddings

    class Embeddings(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return dense_embeddings.embed_query(text)

        async def aembed_text(self, text, **kwargs):
            return await dense_embeddings.aembed_query(text)

    judge = structured_judge(judge_llm)
    embeddings = Embeddings()
    return {
        "answer_correctness": AnswerCorrectness(llm=judge, embeddings=embeddings),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
        "faithfulness": Faithfulness(llm=judge),
    }


async def generate(graph, question):
    contexts = {}
    answer = None
    async for namespace, update in graph.astream(
        {"messages": [("user", question)]}, stream_mode="updates", subgraphs=True
    ):
        if not namespace and "aggregate_answers" in update:
            answer = update["aggregate_answers"]["final_answer"]
        if namespace and "tools" in update:
            for msg in update["tools"]["messages"]:
                if msg.status == "error" or msg.content.startswith("RETRIEVAL_ERROR"):
                    logging.warning("Ignoring failed tool call %s while collecting evidence", msg.name)
                    continue
                if msg.artifact:
                    contexts.update((doc.page_content, None) for doc in msg.artifact)
                elif msg.name == "retrieve_parent_chunks" and msg.content != "NO_PARENT_DOCUMENT":
                    contexts[msg.content] = None
    if not answer or not answer.strip():
        raise ValueError("Graph produced no aggregated answer")
    return answer, list(contexts)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def check_provider(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (401, 403, 404):
        raise RuntimeError(
            f"Provider returned {status}. Check model access and API credentials. "
            "Resume with the same output directory after correcting them."
        ) from exc


async def evaluate(graph, judges, row, path):
    sample = {key: row[key] for key in ("split", "user_input", "reference")}
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else sample.copy()
    if any(result[key] != value for key, value in sample.items()):
        raise ValueError("Dataset changed. Use a fresh output directory.")
    scores = result.setdefault("scores", {})
    result.setdefault("errors", {})
    if graph is None and "response" not in result:
        return result
    if "response" not in result:
        try:
            result["errors"].pop("graph", None)
            result["response"], result["retrieved_contexts"] = await asyncio.wait_for(
                generate(graph, row["user_input"]), timeout=300
            )
        except Exception as exc:
            check_provider(exc)
            detail = getattr(exc, "error", None)
            logging.warning("Graph failed for %s (%s)%s", path.name, type(exc).__name__,
                            f": {detail}" if isinstance(detail, str) else "")
            result["errors"]["graph"] = type(exc).__name__
            save(path, result)
            return result
        save(path, result)

    for name, judge in judges.items():
        if name in scores:
            continue
        result["errors"].pop(name, None)
        inputs = dict(user_input=row["user_input"], response=result["response"])
        if name == "answer_correctness":
            inputs["reference"] = row["reference"]
        if name == "faithfulness":
            if not result["retrieved_contexts"]:
                result["errors"][name] = "No retrieved evidence"
                save(path, result)
                continue
            inputs["retrieved_contexts"] = result["retrieved_contexts"]
        try:
            verdict = await asyncio.wait_for(judge.ascore(**inputs), timeout=240)
            score = float(verdict.value)
            if not math.isfinite(score):
                raise ValueError("Undefined score")
            scores[name] = score
        except Exception as exc:
            check_provider(exc)
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            error = f"{type(exc).__name__} (HTTP {status})" if isinstance(status, int) else type(exc).__name__
            logging.warning("%s failed for %s: %s", name, path.name, error)
            result["errors"][name] = error
        save(path, result)
    return result


def reviewed_rows(full=False, split=None):
    rows = read_rows("workflow200.v2.csv" if full or split else "workflow.dev20.v2.csv")
    return [row for row in rows if row["split"] == split] if split else rows


def read_rows(name):
    return read(DATASETS / name)


def sample_rows():
    rows = read_rows("testset200.dev.csv")
    rng = random.Random(42)
    selected = []
    for kind in sorted({row["question_type"] for row in rows}):
        group = [row for row in rows if row["question_type"] == kind]
        selected.extend(rng.sample(group, len(group) // 5))
    rng.shuffle(selected)
    return selected


async def run_stage(rows, output, concurrency, graph=None, judges=None):
    slots = asyncio.Semaphore(concurrency)

    async def process(i, row):
        async with slots:
            result = await evaluate(graph, judges or {}, row, output / f"{i:03}.json")
            print(i, row["question_type"], result["scores"], result["errors"], flush=True)
            return result

    return await asyncio.gather(*(process(int(row.get("id", i)), row) for i, row in enumerate(rows, 1)))


def report(output, rows, results):
    output.mkdir(parents=True, exist_ok=True)
    summary = {"questions": len(results), "answers": sum("response" in r for r in results)}
    names = METRIC_NAMES
    summary["fully_scored"] = sum(all(n in r["scores"] for n in names) for r in results)
    for name in names:
        values = [r["scores"][name] for r in results if name in r["scores"]]
        summary[name] = {"count": len(values), "mean": mean(values) if values else None}
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "user_input", "reference", "response", *names, "errors"])
        for i, (row, r) in enumerate(zip(rows, results, strict=True), 1):
            writer.writerow([row.get("id", i), r["split"], r["user_input"], r["reference"], r.get("response", ""),
                             *(r["scores"].get(n) for n in names), json.dumps(r["errors"])])
    save(output / "summary.json", summary)
    print(summary, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ollama", action="store_true", help="Generate locally using LLM_MODEL_NAME")
    parser.add_argument("--stage", choices=["generate", "score", "both", "report"], default="both")
    parser.add_argument("--concurrency", type=int, help="Concurrent questions per stage (default 1 for generation, 2 for scoring)")
    parser.add_argument("--gemini-rpm", type=int, default=10, help="Pace Gemini scoring calls per minute (default 10)")
    parser.add_argument("--limit", type=int)
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--full", action="store_true", help="Use all 200 rows in a separate directory")
    dataset.add_argument("--split", choices=["dev", "validation", "test"], help="Run one reviewed split")
    parser.add_argument("--reviewed", action="store_true", help="Use source-reviewed questions (default sample of 20)")
    args = parser.parse_args()
    if args.split and not args.reviewed:
        parser.error("--split requires --reviewed")
    if (args.concurrency is not None and args.concurrency < 1) or (args.limit is not None and args.limit < 1):
        parser.error("Concurrency and limit must be positive")
    if args.gemini_rpm < 1:
        parser.error("--gemini-rpm must be positive")
    load_dotenv()
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    if args.stage in ("score", "both") and not os.getenv("GEMINI_API_KEY"):
        parser.error("Set GEMINI_API_KEY for scoring")
    if args.stage in ("generate", "both") and not args.ollama:
        os.environ.setdefault("GROQ_MAX_RETRIES", "6")
        if not os.getenv("GROQ_API_KEY"):
            parser.error("Set GROQ_API_KEY for generation")
    return args


def prepare_run(args):
    source = args.output
    if source is None:
        provider = "ollama" if args.ollama else "groq"
        source = RUNS / f"{provider}-dev20"

    output = source
    if args.reviewed:
        rows = reviewed_rows(args.full, args.split)
        output = source / ("workflow200-v2" if args.full or args.split else "reviewed-v2")
    elif args.full:
        rows = read_rows("testset200.csv")
        output = source / "full"
    else:
        rows = sample_rows()
    rows = rows[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    return rows, output


def generation_graph(args):
    if args.ollama:
        os.environ.update(GROQ="false", GEMINI="false")
    else:
        os.environ.update(
            GROQ="true", GEMINI="false",
            GROQ_MODEL_NAME="openai/gpt-oss-120b",
            GROQ_UTILITY_MODEL_NAME="openai/gpt-oss-20b",
        )
    from agent.graph import build_graph
    from llm.config import llm, utility_llm

    models = llm.model if args.ollama else (llm.model_name, utility_llm.model_name)
    print("Generation", models, flush=True)
    return build_graph(None)


def scoring_metrics(rpm):
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    judge = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash"),
        google_api_key=os.environ["GEMINI_API_KEY"], temperature=0,
        rate_limiter=InMemoryRateLimiter(requests_per_second=rpm / 60),
    )
    return metrics(judge)


def result_status(results):
    return int(any(r["errors"] or "response" not in r for r in results))


async def main():
    args = parse_args()
    rows, output = prepare_run(args)
    if args.stage in ("generate", "both"):
        results = await run_stage(rows, output, args.concurrency or 1, graph=generation_graph(args))
    if args.stage in ("score", "both"):
        results = await run_stage(rows, output, args.concurrency or 2, judges=scoring_metrics(args.gemini_rpm))
    elif args.stage == "report":
        results = await run_stage(rows, output, 1)
    report(output / args.split if args.split else output, rows, results)
    return 0 if args.stage == "report" else result_status(results)


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("Interrupted. Completed rows are saved. Resume with the same arguments.", flush=True)
        raise SystemExit(130) from None
