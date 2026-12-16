import unittest

from langchain_core.documents import Document

from eval.studies.chunk_grid import covered, make_parents, score, spans


class GridTests(unittest.TestCase):
    def test_contiguous_coverage(self):
        self.assertTrue(covered([(5, 10), (0, 5)], 1, 9))
        self.assertFalse(covered([(0, 4), (5, 9)], 1, 9))
        self.assertEqual(list(spans("abcabc", "a b c")), [(0, 3), (3, 6)])

    def test_source_and_deduplication(self):
        parent = Document(page_content="test", metadata=dict(source="a", start=0, end=4))
        hit = Document(page_content="test", metadata=dict(parent_id="p"))
        evidence = [("a", [(0,4)]), ("b", [(0,4)])]
        result = score([hit,hit], evidence, {"p":parent}, len)
        self.assertEqual(result, dict(recall=.5, complete=0, hit=1, parents=1, tokens=4))

    def test_long_section(self):
        sections = {"a":[Document(page_content="one two three four five six seven eight")]}
        parents = make_parents(sections, len, 6, 12, 5)
        self.assertTrue(all(len(d.page_content)<=12 for _,d in parents))
        ranges = [(d.metadata["start"], d.metadata["end"]) for _,d in parents]
        self.assertTrue(covered(ranges,0,len("onetwothreefourfivesixseveneight")))
