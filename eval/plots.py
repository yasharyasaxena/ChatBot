"""Render a saved comparison with python -m eval.plots report.json."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from html import escape


def summarize(results, k):
    rows = [row for dataset in results.values() for row in dataset["details"] if "scores" in row]
    series = defaultdict(list)
    for row in rows:
        scores = row["scores"]
        for metric in ("parent_recall", "child_recall", "parent_hit_rate", "parent_mrr", "child_mrr"):
            if f"{metric}@{k}" in scores:
                series[metric].append(scores[f"{metric}@{k}"])
        for metric in ("context_precision", "context_recall"):
            if metric in scores:
                series[metric].append(scores[metric])
        ids = row["retrieved_children"]
        expected = row["expected_children"]
        if ids and expected and all(expected):
            series["precision"].append(len(set(expected).intersection(ids)) / len(ids))
        series["chunks"].append(len(ids))
        series["parents"].append(row["unique_parents"])
    return {name: mean(values) for name, values in series.items()}


def plot(runs, output):
    groups = defaultdict(dict)
    for label, results in runs.items():
        config, _, strategy = label.replace(",context=", ",query=").partition(",query=")
        base, _, ranking = config.partition(",candidates=")
        key, _, threshold = base.partition(",threshold=")
        key, _, mode = key.partition(",mode=")
        k = int(key.removeprefix("k="))
        if strategy:
            import re
            if not re.fullmatch(r"[a-z0-9=,._+-]+", config):
                raise ValueError("Invalid comparison settings")
            group = ("-" + config.replace(",", "-"), config.replace(",", " · "))
            setting = strategy
        elif ranking:
            pool, setting = ranking.split(",reranker=")
            if mode not in ("", "dense", "sparse", "hybrid"):
                raise ValueError("Unknown retrieval mode")
            cutoff = str(float(threshold)) if threshold else "none"
            source = mode or "custom"
            group = (f"-{source}-k{k}-threshold-{cutoff}",
                     f"{source} · K={k} · Pool {int(pool)} · Cutoff {cutoff}")
        elif mode:
            cutoff = str(float(threshold)) if threshold else "none"
            group = (f"-k{k}-threshold-{cutoff}", f"Mode at K = {k} · Threshold {cutoff}")
            setting = mode
        elif threshold:
            group = (f"-k{k}", f"Score threshold at K = {k}")
            setting = float(threshold)
        else:
            group = ("", "Requested chunks (K)")
            setting = k
        groups[group][setting] = summarize(results, k)
    for (suffix, axis), points in groups.items():
        suffix = suffix if len(groups) > 1 else ""
        target = output.with_name(output.stem + suffix + ".svg")
        target.write_text(render(points, axis), encoding="utf-8")
        print(f"Graphs saved to {target}")


def render(points, axis):
    panels = [
        ("Recall", [("parent_recall", "Parents"), ("child_recall", "Children")]),
        ("Mean reciprocal rank", [("parent_mrr", "Parents"), ("child_mrr", "Children")]),
        ("Reference matches", [("parent_hit_rate", "Parent hit rate"), ("precision", "Returned child precision")]),
        ("Average context size", [("chunks", "Chunks"), ("parents", "Unique parents")]),
    ]
    if any("context_precision" in p for p in points.values()):
        panels.append(("RAGAS", [("context_precision", "Context precision"), ("context_recall", "Context recall")]))
    height = 145 + len(panels) * 285
    width = max(860, 120 * len(points) + 100)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="#f2f6fa"/>',
           '<g font-family="Segoe UI, sans-serif" fill="#19304a" font-size="14">',
           f'<text x="32" y="42" font-size="25" font-weight="bold">Retrieval comparison · {axis}</text>',
           '<text x="32" y="70">All datasets combined · Each point averages eligible questions · Settings shown at equal intervals</text>']
    for i, (title, lines) in enumerate(panels):
        top = 90 + i * 285
        counts = lines[0][0] == "chunks"
        ceiling = max(1, *(p.get("chunks", 0) for p in points.values())) if counts else 1
        svg.extend([f'<rect x="22" y="{top}" width="{width-44}" height="270" rx="12" fill="white"/>',
                    f'<text x="43" y="{top+30}" font-size="18" font-weight="bold">{title}</text>'])
        for step in range(5):
            y = top + 218 - step * 38
            tick = f"{ceiling*step/4:.1f}" if counts else f"{step*25}%"
            svg.append(f'<path d="M92 {y} H{width-55}" stroke="#dce4ed"/><text x="80" y="{y+5}" text-anchor="end">{tick}</text>')
        for j, (metric, name) in enumerate(lines):
            color = ("#006f73", "#b44613")[j]
            svg.append(f'<text x="{width-430+j*195}" y="{top+30}" fill="{color}" font-weight="bold">● {name}</text>')
            prev = None
            for index, (setting, values) in enumerate(sorted(points.items())):
                x = 115 + (width-200) * index / max(1, len(points)-1)
                if not j:
                    svg.append(f'<text x="{x}" y="{top+251}" text-anchor="middle">{escape(str(setting))}</text>')
                if metric not in values:
                    prev = None
                    continue
                value = values[metric]
                y = top + 218 - value / ceiling * 152
                if prev:
                    svg.append(f'<path d="M{prev} L{x} {y}" stroke="{color}" stroke-width="2.5"/>')
                prev = f"{x} {y}"
                label = f"{value:.2f}" if counts else f"{value:.1%}"
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="{x}" y="{y+(-10 if not j else 18)}" text-anchor="middle" fill="{color}">{label}</text>')
    svg.append(f'<text x="32" y="{height-25}">Returned precision uses distinct matching child IDs per nonempty result. Missing values are omitted.</text></g></svg>')
    return "\n".join(svg)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    plot(json.loads(path.read_text(encoding="utf-8")), path)
