"""Exercise the serving path against a temporary Qdrant and mocked parent storage."""
import importlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient, models

from pdf.retrieval_config import INDEX, TOP_K


class Dense(Embeddings):
    def __init__(self):
        self._client = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, **kwargs: text.split()),
            max_seq_length=384, get_embedding_dimension=lambda: 2)

    def embed_documents(self, texts):
        return [[1., 0.] for _ in texts]

    def embed_query(self, text):
        return [1., 0.]


class Sparse(SparseEmbeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return SparseVector(indices=[1], values=[1.])


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_versioned_ingest_and_search(self):
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)

        def ensure(name, dim):
            if not client.collection_exists(name):
                client.create_collection(name, vectors_config=models.VectorParams(
                    distance=models.Distance.COSINE, size=dim),
                    sparse_vectors_config={"sparse": models.SparseVectorParams()})

        ensure("pdf_child_chunks", 2)
        modules = {"qdrant.config": SimpleNamespace(client=client, ensure_collection=ensure),
                   "llm.config": SimpleNamespace(dense_embeddings=Dense(), sparse_embeddings=Sparse())}
        with patch.dict(sys.modules, modules), TemporaryDirectory() as folder:
            runtime = importlib.import_module("pdf.chunking")
            self.assertEqual(len(client.get_collections().collections), 1)
            source = Path(folder) / "Garden-Homes.md"
            source.write_text("## Amenities\n" + "Garden view. " * 150)
            parents = Mock()
            with patch.object(runtime, "get_parents", return_value=parents):
                docs, _ = runtime.index_documents(folder)
                self.assertGreater(len(docs), 1)
                source.write_text("## Amenities\nOutdoor pool.")
                docs, _ = runtime.index_documents(folder)
                runtime.index_documents(folder)
            name = "pdf_child_chunks" + INDEX.suffix
            self.assertEqual(client.count(name).count, 1)
            self.assertEqual(client.count("pdf_child_chunks").count, 0)
            point = client.scroll(name)[0][0]
            self.assertTrue(point.payload["page_content"].startswith("Garden Homes | Amenities"))
            hits = await runtime.search_by_mode("pool")
            self.assertEqual(hits[0].page_content, docs[0].page_content)
            self.assertNotIn("original_text", hits[0].metadata)
            self.assertEqual(runtime.search_by_mode.__defaults__[0], TOP_K)
