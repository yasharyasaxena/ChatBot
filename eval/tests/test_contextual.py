import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.documents import Document

from eval.studies.contextual import generate, index_texts, metadata_prefix, original_search, score_saved


class ContextualTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(page_content="The building has a garden.", metadata={
            "source": "Project-West.pdf", "H2": "Amenities", "parent_id": "p", "child_id": "c"})

    def test_index_only_context(self):
        prefix = metadata_prefix(self.doc)
        self.assertEqual(prefix, "Project West | Amenities")
        enriched = index_texts([self.doc], [prefix])[0]
        self.assertEqual(enriched, prefix + "\n\n" + self.doc.page_content)
        self.assertEqual(index_texts([self.doc], [""]), [self.doc.page_content])
        store = Mock()
        store.similarity_search.return_value = [Document(page_content=enriched, metadata={"child_id": "c"})]
        search = original_search(store, {"c": self.doc})
        self.assertIs(search("garden", 7, 0.0)[0], self.doc)
        store.similarity_search.assert_called_once_with("garden", k=7, score_threshold=0.0)

    def test_context_cache(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(done_reason="stop", prompt_eval_count=100,
            message=SimpleNamespace(content='{"summary_1":"Project West garden"}'))
        with TemporaryDirectory() as folder, patch("eval.studies.contextual.CACHE", Path(folder)):
            for context in ("same", "same", "changed"):
                labels = generate(client, "model", "source", context, [self.doc], "parent")
                self.assertEqual(labels, ["Project West garden"])
            self.assertEqual(client.chat.call_count, 2)

    def test_empty_label_retry(self):
        client = Mock()
        client.chat.side_effect = [
            SimpleNamespace(done_reason="stop", prompt_eval_count=90,
                            message=SimpleNamespace(content=json.dumps({"summary_1": text})))
            for text in ["", "Project West garden"]]
        with TemporaryDirectory() as folder, patch("eval.studies.contextual.CACHE", Path(folder)):
            labels = generate(client, "model", "source", "context", [self.doc], "parent")
            self.assertEqual(labels, ["Project West garden"])
            self.assertEqual(client.chat.call_count, 2)


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay(self):
        label = "k=1,mode=hybrid,context=parent"
        doc = Document(page_content="original", metadata={"child_id": "c", "parent_id": "p"})
        row = dict(user_input="query", reference_contexts=["original"],
                   reference_child_ids=["c"], reference_parent_ids=["p"])
        report = dict(errors=0, questions=1, details=[dict(query="query", retrieved_children=["c"])])
        judge = AsyncMock(return_value={"context_recall": 1.0, "context_precision": 1.0})
        with TemporaryDirectory() as folder, patch("eval.studies.contextual.local_judge", return_value=judge), \
                patch("eval.studies.contextual.chunk_documents", return_value=([doc], [])), \
                patch("eval.retrieval.read", return_value=[row]):
            args = SimpleNamespace(model="local", score_saved=Path(folder)/"raw.json",
                                   output=Path(folder)/"score.json")
            args.score_saved.write_text(json.dumps({label: {"sample": report}}))
            await score_saved(args)
            judge.assert_awaited_once_with(row, [doc])
            result = json.loads(args.output.read_text())[label]["sample"]
            self.assertEqual(result["metrics"]["context_recall"]["mean"], 1)
            self.assertTrue(args.output.with_suffix(".svg").exists())
