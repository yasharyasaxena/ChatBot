"""Attach positional IDs to RAGAS CSVs without overwriting their source."""
import argparse
import ast
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path


DATASETS = Path(__file__).parent / "datasets"


def dataset_path(path):
    path = Path(path)
    if path.parent == Path(".") and not path.exists():
        return DATASETS / path
    return path


def values(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = ast.literal_eval(raw)
    if isinstance(raw, (str, dict)) or not isinstance(raw, (list, tuple)) and not hasattr(raw, "tolist"):
        raise ValueError("Expected an array of contexts or IDs")
    return list(raw)


def read(path):
    data = dataset_path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or any(not row.get("user_input", "").strip() for row in rows):
        raise ValueError(f"{path}: expected nonempty user_input rows")
    return rows


def key(text):
    return " ".join(re.sub(r"^<\d+-hop>\s*", "", text.strip()).split())


def lookup(chunks):
    index = defaultdict(list)
    for doc in chunks:
        index[key(doc.page_content)].append(doc.metadata)
    return index


def annotate(rows, chunks):
    index = lookup(chunks)
    output = []
    for row in rows:
        contexts = values(row["reference_contexts"])
        matches = [index[key(text)] for text in contexts]
        result = dict(row, reference_contexts=json.dumps(contexts, ensure_ascii=False))
        for level in ("child", "parent"):
            ids = []
            for candidates in matches:
                options = {m[level + "_id"] for m in candidates}
                ids.append(options.pop() if len(options) == 1 else None)
            result[f"reference_{level}_ids"] = json.dumps(ids)
        output.append(result)
    return output


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    ids = [i for row in rows for i in values(row["reference_child_ids"])]
    print(f"{path}: {len(ids)-ids.count(None)}/{len(ids)} child references resolved")


if __name__ == "__main__":
    from pdf.legacy_chunks import chunk_documents

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    chunks, _ = chunk_documents()
    for path in parser.parse_args().files:
        path = dataset_path(path)
        save(path.with_suffix(".ids.csv"), annotate(read(path), chunks))
