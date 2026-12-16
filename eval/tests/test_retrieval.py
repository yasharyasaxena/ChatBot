import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from eval.references import annotate, key, read, values
from eval.retrieval import compare, evaluate, metrics, ragas_judge
from pdf.legacy_chunks import chunk_documents


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    def test_reference_remap(self):
        from eval.retrieval import remap_references
        passages = {("child", "example.pdf"): [("abc", "c1"), ("bcd", "c2")],
                    ("parent", "example.pdf"): [("abcd", "p1")]}
        children, parents = remap_references(["a b", "bc", "abcd"], ["example_parent_0"]*3, passages)
        self.assertEqual(children, ["c1", None, None])
        self.assertEqual(parents, ["p1"]*3)

    async def test_single_rewrite_preserves_original(self):
        from eval.studies.decompose import Plan, plan_query
        planner = AsyncMock(return_value=Plan(subquestions=["A rewrite?", "A rewrite?"]))
        model = SimpleNamespace(with_structured_output=lambda schema: SimpleNamespace(ainvoke=planner))
        self.assertEqual(await plan_query(model, "Original?"), [])

    async def test_decomposition(self):
        from eval.retrieval import compare_queries
        from eval.studies.decompose import Plan
        row = read("testset.ids.csv")[0]
        rows = [dict(row, user_input=q) for q in ("Compare Acme with Apex", "Research and development?")]
        planner = AsyncMock(side_effect=[Plan(subquestions=["Acme?", "Apex?"]), Plan(subquestions=[])])
        model = SimpleNamespace(with_structured_output=lambda schema: SimpleNamespace(ainvoke=planner))
        calls = []

        def search(query, limit, mode, score_threshold):
            calls.append((query, limit, mode, score_threshold))
            ids = {"Acme?": ["a", "b"], "Apex?": ["c"]}.get(query, ["a", "d", "e"])
            return [Document(page_content=i, metadata=dict(child_id=i, parent_id="p")) for i in ids]

        with patch("eval.retrieval.read", return_value=rows):
            runs = await compare_queries(search, ["sample"], [3], None, [0.0], ["hybrid"], None, 30, model)
        original, decomposed = [r["sample"]["details"] for r in runs.values()]
        self.assertEqual(original[0]["retrieved_children"], ["a", "d", "e"])
        self.assertEqual(decomposed[0]["retrieved_children"], ["a", "c", "d"])
        self.assertEqual(decomposed[0]["subquestions"], ["Acme?", "Apex?"])
        self.assertEqual(decomposed[1]["subquestions"], [])
        self.assertEqual(decomposed[1]["retrieved_children"], original[1]["retrieved_children"])
        self.assertEqual(len(calls), 4)
        self.assertEqual(planner.await_count, 2)

    async def test_reranking(self):
        row = read("testset.ids.csv")[0]
        docs = [Document(page_content="other", metadata={"parent_id": "other", "child_id": "other"}),
                Document(page_content="answer", metadata={
                    "parent_id": values(row["reference_parent_ids"])[0],
                    "child_id": values(row["reference_child_ids"])[0]})]
        search = AsyncMock(spec=[], return_value=docs)
        with patch("eval.retrieval.read", return_value=[row]), patch("eval.studies.rerank.encoder") as encoder:
            encoder.return_value.rank.return_value = [{"corpus_id": 1}, {"corpus_id": 0}]
            runs = await compare(search, ["sample"], [1, 2], modes=["hybrid"],
                                 thresholds=[0.0], rerankers=["none", "minilm"], candidates=3)
            search.assert_awaited_once_with(query=row["user_input"], limit=3, mode="hybrid", score_threshold=0.0)
            encoder.return_value.rank.assert_called_once()
        prefix = "k=1,mode=hybrid,threshold=0.0,candidates=3,reranker="
        for name, score in [("none", 0), ("minilm", 1)]:
            result = runs[prefix + name]["sample"]
            self.assertEqual(result["metrics"]["child_mrr@1"]["mean"], score)
            self.assertEqual(result["averages"]["returned_chunks"], 1)
        with self.assertRaises(ValueError):
            await compare(search, ["sample"], [7], candidates=5, rerankers=["minilm"])

    async def test_modes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from xml.etree.ElementTree import parse
        from eval.plots import plot

        calls = []

        async def search(query, limit, mode, score_threshold=None):
            calls.append((limit, mode, score_threshold))
            return []

        row = read("testset.ids.csv")[0]
        modes = ["dense", "sparse", "hybrid"]
        with patch("eval.retrieval.read", return_value=[row]):
            runs = await compare(search, ["sample"], [7], modes=modes)
            self.assertEqual(calls, [(7, mode, None) for mode in modes])
            grid = await compare(search, ["sample"], [3, 7], thresholds=[0, 0.3], modes=modes)
        self.assertEqual(len(grid), 12)
        self.assertIn((3, "sparse", 0), calls)
        self.assertIn((7, "hybrid", 0.3), calls)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "modes.json"
            plot(runs, output)
            labels = set(parse(output.with_suffix(".svg")).getroot().itertext())
            self.assertTrue(set(modes).issubset(labels))
            plot(grid, output)
            self.assertEqual(len(list(Path(directory).glob("modes-k*.svg"))), 4)

    async def test_thresholds(self):
        from eval.plots import render, summarize
        from xml.etree.ElementTree import fromstring
        row = read("testset.ids.csv")[0]
        store = AsyncMock(spec=[], return_value=[])
        with patch("eval.retrieval.read", return_value=[row]):
            runs = await compare(store, ["sample"], [7], thresholds=[0.0, 0.3, 0.3])
        self.assertEqual([call.kwargs["score_threshold"] for call in store.await_args_list], [0, 0.3])
        self.assertEqual(store.await_args.kwargs["limit"], 7)
        result = summarize(runs["k=7,threshold=0.0"], 7)
        self.assertEqual(result["parent_recall"], 0)
        self.assertNotIn("precision", result)
        fromstring(render({0: result}, "Threshold"))

    async def test_compare(self):
        path = "testset.ids.csv"
        row = read(path)[0]
        doc = Document(page_content="text", metadata={
            "parent_id": values(row["reference_parent_ids"])[0],
            "child_id": values(row["reference_child_ids"])[0]})
        limits = []

        def search(query, limit):
            limits.append(limit)
            return [doc, doc][:limit]

        with patch("eval.retrieval.read", return_value=[row]):
            runs = await compare(search, [path], [1, 3, 3])
        self.assertEqual(limits, [1, 3])
        self.assertEqual(runs["1"][path]["averages"]["returned_chunks"], 1)
        self.assertEqual(runs["3"][path]["averages"], dict(returned_chunks=2, unique_parents=1))
        self.assertEqual(runs["3"][path]["metrics"]["child_precision@3"]["mean"], 1/3)

    async def test_ragas_scoring(self):
        def structured(schema):
            response = (dict(verdict=1, reason="Supported") if "verdict" in schema.model_fields
                        else dict(classifications=[dict(statement="Paris", reason="Supported",
                                                        attributed=1)]))
            return SimpleNamespace(ainvoke=AsyncMock(return_value=schema(**response)))

        config = SimpleNamespace(llm=SimpleNamespace(with_structured_output=structured))
        with patch.dict("sys.modules", {"llm.config": config}):
            scores = await ragas_judge()(dict(user_input="Capital of France?", reference="Paris"),
                                         [Document(page_content="Paris is the capital of France.")])
        self.assertAlmostEqual(scores["context_precision"], 1)
        self.assertAlmostEqual(scores["context_recall"], 1)

    def test_ranking(self):
        self.assertEqual(metrics(["a", "b"], ["x", "a", "a", "b"], 3),
                         dict(precision=1/3, recall=.5, hit_rate=1, mrr=.5))

    def test_ambiguous(self):
        docs = [Document(page_content="same", metadata=dict(parent_id="p", child_id=i))
                for i in ("a", "b")]
        row = annotate([dict(reference_contexts=["<1-hop>\n\nsame"])], docs)[0]
        self.assertEqual(values(row["reference_child_ids"]), [None])
        self.assertEqual(values(row["reference_parent_ids"]), ["p"])

    async def test_tool(self):
        store = AsyncMock()
        config = SimpleNamespace(llm=ChatOllama(model="offline"))
        with patch.dict("sys.modules", {"pdf.chunking": SimpleNamespace(
                search_by_mode=store.asimilarity_search, get_parents=None), "llm.config": config}):
            from tools.tools import search_child_chunks
            judge = ragas_judge()
            self.assertEqual((await judge({}, []))["context_recall"], 0)
            store.asimilarity_search.return_value = []
            self.assertEqual(await search_child_chunks.ainvoke({"query": "empty"}), "NO_RELEVANT_CHUNKS")
            files = ["testset.ids.csv", "testset1.ids.csv"]
            chunks, _ = chunk_documents()
            for path in files:
                rows = read(path)
                self.assertEqual(annotate(read(path.replace(".ids", "")), chunks), rows)
                for row in rows:
                    self.assertTrue(all(values(row["reference_child_ids"])))
            row = read(files[0])[0]
            doc = Document(page_content=key(values(row["reference_contexts"])[0]),
                           metadata={"parent_id": values(row["reference_parent_ids"])[0]})
            store.asimilarity_search.side_effect = [[doc], RuntimeError("down")] + [[]] * 22
            report = await evaluate(search_child_chunks, files, k=3)
            first = report[files[0]]
            self.assertEqual(first["errors"], 1)
            self.assertEqual(first["details"][0]["scores"]["child_hit_rate@3"], 1)
            self.assertEqual(first["metrics"]["child_hit_rate@3"]["count"], 11)
            self.assertEqual(report[files[1]]["metrics"]["parent_recall@3"]["mean"], 0)
