import unittest
from itertools import combinations
from collections import Counter
from eval.references import read, annotate, values
from types import SimpleNamespace

from eval.gen import normalized, pools, quotas, validate


class GenerationTests(unittest.TestCase):
    def test_exported_benchmark(self):
        from pdf.legacy_chunks import chunk_documents
        rows = read("testset200.csv")
        self.assertEqual(len(rows), 200)
        chunks, _ = chunk_documents()
        self.assertTrue(annotate(rows, chunks) == rows)
        seen = [normalized(r["user_input"]) for f in ("testset.ids.csv", "testset1.ids.csv") for r in read(f)]
        parents = []
        for split, targets in quotas(200, [60, 40, 30, 30, 20, 20]).items():
            subset = read(f"testset200.{split}.csv")
            self.assertTrue(subset == [r for r in rows if r["split"] == split])
            self.assertEqual(Counter(r["question_type"] for r in subset), targets)
            parents.append({p for r in subset for p in values(r["reference_parent_ids"])})
            for row in subset:
                self.assertTrue(all(values(row["reference_child_ids"]) + values(row["reference_parent_ids"])))
                seen.append(normalized(row["user_input"]))
        self.assertEqual(len(set(seen)), len(seen))
        self.assertTrue(all(a.isdisjoint(b) for a,b in combinations(parents, 2)))

    def test_balanced_distribution(self):
        weights = [60, 40, 30, 30, 20, 20]
        counts = quotas(200, weights)
        self.assertEqual([sum(row.values()) for row in counts.values()], [100, 50, 50])
        self.assertEqual([sum(col) for col in zip(*(row.values() for row in counts.values()))], weights)
        for size in [1, 3, 7, 101]:
            self.assertEqual(sum(sum(row.values()) for row in quotas(size, weights).values()), size)

    def test_parent_isolation(self):
        chunks = [SimpleNamespace(metadata=dict(source="A", parent_id=i, child_id=(i,j)),
                    page_content=f"{i} {j} Project has many leisure amenities for the residents and guests near the city")
                  for i in range(12) for j in range(2)]
        result = pools(chunks, 42)
        self.assertEqual(result, pools(chunks, 42))
        parents = [{d.metadata["parent_id"] for d in subset} for subset in result.values()]
        self.assertEqual([len(p) for p in parents], [6, 3, 3])
        self.assertEqual(len(set.union(*parents)), 12)

    def test_duplicates_and_unsupported_numbers(self):
        question = "How many floors does Max Tower have?"
        docs = [SimpleNamespace(page_content="Max Tower has 12 floors.")]
        self.assertIsNone(validate(question, "12 floors", docs, "numerical", []))
        self.assertEqual(validate(question, "12 floors", docs, "numerical",
                                  [normalized(question.upper())]), "duplicate")
        self.assertEqual(validate(question, "13 floors", docs, "numerical", []), "number")
