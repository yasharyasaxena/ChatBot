import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from eval.workflow import evaluate, report, reviewed_rows, run_stage, sample_rows


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    def test_reviewed_splits_keep_checkpoint_ids_in_reports(self):
        import csv

        full = reviewed_rows(full=True)
        self.assertEqual(len(full), 200)
        for split, count in (("dev", 100), ("validation", 50), ("test", 50)):
            rows = reviewed_rows(split=split)
            self.assertEqual(len(rows), count)
            self.assertEqual(rows, [row for row in full if row["split"] == split])

        row = next(row for row in full if row["id"] != "1")
        result = dict(row, scores={}, errors={})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            report(path, [row], [result])
            with (path / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["id"], row["id"])

    async def test_model_not_found_stops_before_writing_failed_rows(self):
        from unittest.mock import patch
        error = RuntimeError("unavailable model")
        error.status_code = 404
        with tempfile.TemporaryDirectory() as folder, patch("eval.workflow.generate", side_effect=error):
            path = Path(folder) / "001.json"
            with self.assertRaisesRegex(RuntimeError, "Provider returned 404"):
                await evaluate(object(), {}, sample_rows()[0], path)
            self.assertFalse(path.exists())

    def test_sample(self):
        from collections import Counter
        rows = sample_rows()
        self.assertEqual(rows, sample_rows())
        self.assertEqual({r["split"] for r in rows}, {"dev"})
        self.assertEqual(Counter(r["question_type"] for r in rows),
                         dict(factual=6, multi=4, comparison=3, indirect=3, numerical=2, conversational=2))

    async def test_concurrency(self):
        import asyncio
        from unittest.mock import patch
        active = peak = 0

        async def fake(*args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return {"scores": {}, "errors": {}}

        with patch("eval.workflow.evaluate", fake):
            await run_stage(sample_rows()[:5], Path("."), 2)
        self.assertEqual(peak, 2)

    async def test_final_answer_and_evidence(self):
        class Graph:
            async def astream(self, state, **kwargs):
                self.input = state
                msg = SimpleNamespace(status="success", content="text",
                                      artifact=[SimpleNamespace(page_content="actual evidence")])
                yield ("agent:1",), {"tools": {"messages": [msg]}}
                yield (), {"agent": {"agent_answers": [{"answer": "partial"}]}}
                yield (), {"aggregate_answers": {"final_answer": "synthesis"}}

        graph = Graph()
        row = dict(user_input="question", reference="gold", split="dev", reference_contexts="unused")
        judges = {name: AsyncMock() for name in ("answer_correctness", "answer_relevancy", "faithfulness")}
        for judge in judges.values():
            judge.ascore.return_value = SimpleNamespace(value=0.8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1.json"
            generated = await evaluate(graph, {}, row, path)
            self.assertEqual(generated["scores"], {})
            result = await evaluate(None, judges, row, path)
            self.assertEqual(result, await evaluate(None, judges, row, path))
        self.assertEqual(graph.input, {"messages": [("user", "question")]})
        self.assertEqual(result["errors"], {})
        inputs = dict(user_input="question", response="synthesis")
        judges["answer_correctness"].ascore.assert_awaited_once_with(**inputs, reference="gold")
        judges["answer_relevancy"].ascore.assert_awaited_once_with(**inputs)
        judges["faithfulness"].ascore.assert_awaited_once_with(**inputs, retrieved_contexts=["actual evidence"])

    async def test_agent_search_uses_benchmarked_k(self):
        import sys
        from unittest.mock import patch
        from pdf.retrieval_config import TOP_K

        search = AsyncMock(return_value=[])
        stub = SimpleNamespace(search_by_mode=search, get_parents=None)
        with patch.dict(sys.modules, {"pdf.chunking": stub}):
            sys.modules.pop("tools.tools", None)
            from tools.tools import search_child_chunks
            self.assertEqual(set(search_child_chunks.args), {"query"})
            for kwargs in [{}, {"limit": None}, {"limit": 3}]:
                await search_child_chunks.ainvoke({"query": "water", **kwargs})
                search.assert_awaited_with("water", TOP_K)
