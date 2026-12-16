"""Resumable, source-grounded question generation for RAGAS."""
import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz
from eval.references import annotate, key, lookup, read, save, values

TYPES = {
    "factual": "Ask for one specific fact.",
    "multi": "Ask a coherent two-part question requiring one fact from EACH passage about this project.",
    "comparison": "Compare both named projects on a related topic. Ask for one detail from each.",
    "indirect": "Describe a buyer's need using different vocabulary from the evidence and ask which feature meets it.",
    "numerical": "Ask for a specific quantity or measurement with units. Avoid phone numbers and IDs.",
    "conversational": "Ask a natural, informal first-person question such as a prospective buyer might ask.",
}
SPLITS = ("dev", "validation", "test")
PROJECTS = {"222-rajpur-brochure.pdf": "222 Rajpur", "E128-Skyvilla-Document.pdf": "Estate 128",
            "Max-Square-Brochure.pdf": "Max Square", "max-house-brochure.pdf": "Max House",
            "max-towers-brochure.pdf": "Max Towers"}


def allocate(n, weights):
    total = sum(weights)
    counts = [n*w//total for w in weights]
    for i in sorted(range(len(weights)), key=lambda i: -(n*weights[i] % total))[:n-sum(counts)]:
        counts[i] += 1
    return counts


def quotas(size, weights):
    remaining = allocate(size, weights)
    result = {}
    for split, count in zip(SPLITS, allocate(size, [2, 1, 1])):
        amounts = allocate(count, remaining) if count else [0]*len(weights)
        result[split] = dict(zip(TYPES, amounts))
        remaining = [a-b for a, b in zip(remaining, amounts)]
    return result


def pools(chunks, seed):
    index = lookup(chunks)
    groups = defaultdict(lambda: defaultdict(list))
    for doc in chunks:
        text = key(doc.page_content)
        if len(index[text]) == 1 and len(re.findall(r"[a-zA-Z]{3,}", text)) >= 12:
            groups[doc.metadata["source"]][doc.metadata["parent_id"]].append(doc)
    rng = random.Random(seed)
    result = {s: [] for s in SPLITS}
    for parents in groups.values():
        ids = sorted(parents)
        rng.shuffle(ids)
        for split, count in zip(SPLITS, allocate(len(ids), [2, 1, 1])):
            for pid in ids[:count]:
                result[split].extend(parents[pid])
            ids = ids[count:]
    return result


def choose(pool, kind, usage, rng):
    def priority(d):
        return usage[d.metadata["child_id"]] + rng.random()
    eligible = [d for d in pool if kind != "numerical" or re.search(r"\d", d.page_content)]
    if not eligible:
        raise ValueError(f"No eligible passages for {kind}")
    if kind not in ("multi", "comparison"):
        return [min(eligible, key=priority)]
    for first in sorted(eligible, key=priority):
        others = [d for d in pool if d.metadata["parent_id"] != first.metadata["parent_id"]
                  and (d.metadata["source"] == first.metadata["source"]) == (kind == "multi")]
        if others:
            def terms(doc):
                return set(re.findall(r"[a-z]{5,}", doc.page_content.lower())) - {"image", "their", "which"}
            words = terms(first)
            second = min(others, key=lambda d: priority(d) - min(4, len(words & terms(d))))
            return [first, second]
    raise ValueError(f"Not enough distinct sources for {kind}")


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def validate(question, answer, docs, kind, seen):
    q = normalized(question)
    if len(q.split()) < 5 or not answer or len(answer) > 650 or not question.endswith("?"):
        return "format"
    if "?" in answer or re.search(r"\b(passage|excerpt|provided text|insufficient|not (?:explicitly )?(?:given|provided|specified|stated|mentioned|listed|available|included|clear)|cannot be determined|unknown|given information|provided information|does not|no information|account number|IFSC)\b",
                 question + " " + answer, re.I):
        return "unsupported"
    if any(fuzz.ratio(q, old) >= 90 or fuzz.token_sort_ratio(q, old) >= 92 for old in seen):
        return "duplicate"
    evidence = " ".join(d.page_content for d in docs)
    if kind == "numerical" and not re.search(r"\d", answer):
        return "non_numeric"
    sources = " ".join(PROJECTS.get(d.metadata.get("source"), "") for d in docs if hasattr(d, "metadata"))
    if set(re.findall(r"\d+(?:\.\d+)?", answer)) - set(re.findall(r"\d+(?:\.\d+)?", evidence + " " + sources)):
        return "number"
    for d in docs:
        if not set(normalized(d.page_content).split()) & {w for w in normalized(answer).split() if len(w) >= 4 or w.isdigit()}:
            return "overlap"
    return None


def synthesize(client, model, docs, kind, seed):
    evidence = "\n".join(PROJECTS.get(d.metadata["source"], d.metadata["source"]) + ": " + d.page_content
                         for d in docs)
    prompt = f"""Write ONE realistic standalone English real estate customer question and its brief factual answer.
{TYPES[kind]} Explicitly name the project(s) in the question. Require every source below.
Use only stated facts. Retain exact names, measurements and numbers. No references to passages or documents.
Choose a fact with an explicit answer. Use a short direct answer of at most 35 words. Never ask a follow-up.
Do not ask about account numbers, personal data, or unreadable diagrams. If unsuitable return empty strings.
Sources:\n{evidence}"""
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in ("question", "answer")},
              "required": ["question", "answer"], "additionalProperties": False}
    response = client.chat(model=model, messages=[{"role": "user", "content": prompt}], format=schema,
                           options={"temperature": 0.6, "seed": seed, "num_predict": 240, "num_ctx": 4096})
    if response.done_reason == "length":
        return "", ""
    data = json.loads(response.message.content)
    return data["question"].strip(), data["answer"].strip()


def supported(client, model, question, answer, docs):
    evidence = "\n".join(PROJECTS.get(d.metadata["source"], d.metadata["source"]) + ": " + d.page_content
                         for d in docs)
    prompt = f"""Review a real-estate question for a retrieval test. Are all claims supported by the sources?
Reject invented facts, incorrect numbers, unanswerable or vague questions, unanswered parts and irrelevant sources.
Accept only when the answer directly answers the question and every source is relevant.
Sources:\n{evidence}\nQuestion: {question}\nAnswer: {answer}\nReturn whether it passes."""
    schema = {"type":"object", "properties":{"pass":{"type":"boolean"}}, "required":["pass"]}
    result = client.chat(model=model, messages=[{"role":"user","content":prompt}], format=schema,
                         options={"temperature":0, "num_predict":24, "num_ctx":4096})
    return result.done_reason != "length" and json.loads(result.message.content)["pass"]


def main():
    from ollama import Client
    from pdf.legacy_chunks import chunk_documents
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("testset200.csv"))
    parser.add_argument("--weights", type=int, nargs=6, default=[60, 40, 30, 30, 20, 20])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    if args.size < 1 or args.batch_size < 1 or min(args.weights) < 0 or not sum(args.weights):
        parser.error("Use positive size and batch size and nonnegative weights with a positive sum")
    out = args.output
    if out.suffix.lower() != ".csv":
        parser.error("Choose a .csv output")
    def sibling(suffix):
        return out.with_name(out.stem + suffix)
    files = {s: sibling(f".{s}.csv") for s in SPLITS}
    report = sibling(".quality.json")
    if any(p.exists() for p in [out, *files.values(), report]):
        parser.error("Output exists. Choose a fresh --output to preserve the completed dataset.")
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks, _ = chunk_documents()
    partitions = pools(chunks, args.seed)
    targets = quotas(args.size, args.weights)
    excluded = [normalized(r["user_input"]) for p in ("testset.ids.csv", "testset1.ids.csv")
                for r in read(p)]
    identity = ["review-v2", str(out.resolve()), args.model, args.seed, targets, excluded,
                [(d.metadata["child_id"], d.page_content) for d in chunks]]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    checkpoint = Path(".eval-cache/generation") / (digest + ".json")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(checkpoint.read_text(encoding="utf8")) if checkpoint.exists() else {
        "rows": [], "attempts": 0, "rejected": {}, "usage": {}}
    rows = state["rows"]
    seen = excluded + [normalized(r["user_input"]) for r in rows]
    usage = Counter(state["usage"])
    rejected = Counter(state["rejected"])
    client = Client(host="http://127.0.0.1:11434", timeout=180)
    schedule = [(s, t) for s in SPLITS for t, n in targets[s].items() for _ in range(n)]
    random.Random(args.seed).shuffle(schedule)
    for split, kind in schedule[len(rows):]:
        for _ in range(30):
            state["attempts"] += 1
            seed = args.seed + state["attempts"]
            docs = choose(partitions[split], kind, usage, random.Random(seed))
            question, answer = synthesize(client, args.model, docs, kind, seed)
            usage.update(d.metadata["child_id"] for d in docs)
            issue = validate(question, answer, docs, kind, seen)
            if not issue and not supported(client, args.model, question, answer, docs):
                issue = "review"
            if issue:
                rejected[issue] += 1
            else:
                seen.append(normalized(question))
                rows.append(dict(user_input=question, reference=answer, reference_contexts=[d.page_content for d in docs],
                                 synthesizer_name="local_" + kind, question_type=kind, split=split))
            state.update(usage=usage, rejected=rejected)
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf8")
            for retry in range(20):
                try:
                    tmp.replace(checkpoint)
                    break
                except PermissionError:
                    if retry == 19:
                        raise
                    time.sleep(0.1)
            if not issue:
                if len(rows) % args.batch_size == 0:
                    print(f"{len(rows)}/{args.size} accepted after {state['attempts']} attempts", flush=True)
                break
        else:
            raise SystemExit(f"Could not fill {split}/{kind}. Progress saved in {checkpoint}")
    from ragas.testset.synthesizers.testset_schema import Testset
    samples = Testset.from_list([{k: v for k,v in r.items() if k not in ('split','question_type')} for r in rows]).to_list()
    mapped = annotate(samples, chunks)
    for row, original in zip(mapped, rows, strict=True):
        row.update(split=original["split"], question_type=original["question_type"])
        if not all(values(row["reference_child_ids"]) + values(row["reference_parent_ids"])):
            raise ValueError("Unresolved reference")
    save(out, mapped)
    for split, path in files.items():
        subset = [r for r in mapped if r["split"] == split]
        if subset:
            save(path, subset)
    report.write_text(json.dumps(dict(size=len(rows), model=args.model, seed=args.seed, attempts=state["attempts"],
        rejected=rejected, distribution=targets, excluded=len(excluded)), indent=2), encoding="utf8")


if __name__ == "__main__":
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    main()
