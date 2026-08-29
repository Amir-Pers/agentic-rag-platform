"""
Unit tests for the NoOp reranker.

The NoOp reranker does not change candidate ranking.
It simply returns the existing candidate order.

Run with:

    python -m unittest rag.tests.phase12.test_reranker_none -v
"""

import unittest

from rag.reranker.none import NoOpReranker


class TestNoOpReranker(unittest.TestCase):

    def setUp(self):
        self.reranker = NoOpReranker()

        self.query = "لغو رزرو هتل عباسی"

        self.candidates = [
            {
                "id": 5,
                "document_id": 1,
                "chunk_index": 3,
                "content": "شرایط لغو رزرو هتل عباسی",
                "source": "abbasi.pdf",
                "page": 12,
                "section": "شرایط لغو رزرو",
                "hybrid_score": 0.79,
            },
            {
                "id": 12,
                "document_id": 1,
                "chunk_index": 5,
                "content": "شرایط لغو رزرو هتل دیگری",
                "source": "abbasi.pdf",
                "page": 13,
                "section": "رزرو",
                "hybrid_score": 0.67,
            },
        ]

    def test_preserves_order(self):
        results = self.reranker.rerank(
            query=self.query,
            candidates=self.candidates,
            top_k=2,
        )

        self.assertEqual(
            [result["id"] for result in results],
            [5, 12],
        )

    def test_applies_top_k(self):
        results = self.reranker.rerank(
            query=self.query,
            candidates=self.candidates,
            top_k=1,
        )

        self.assertEqual(
            len(results),
            1,
        )

        self.assertEqual(
            results[0]["id"],
            5,
        )

    def test_preserves_metadata(self):
        results = self.reranker.rerank(
            query=self.query,
            candidates=self.candidates,
            top_k=2,
        )

        self.assertEqual(
            results[0]["document_id"],
            1,
        )

        self.assertEqual(
            results[0]["chunk_index"],
            3,
        )

        self.assertEqual(
            results[0]["source"],
            "abbasi.pdf",
        )

        self.assertEqual(
            results[0]["page"],
            12,
        )

        self.assertEqual(
            results[0]["section"],
            "شرایط لغو رزرو",
        )

    def test_does_not_mutate_candidates(self):
        original = [
            candidate.copy()
            for candidate in self.candidates
        ]

        self.reranker.rerank(
            query=self.query,
            candidates=self.candidates,
            top_k=2,
        )

        self.assertEqual(
            self.candidates,
            original,
        )

    def test_empty_candidates(self):
        results = self.reranker.rerank(
            query=self.query,
            candidates=[],
            top_k=5,
        )

        self.assertEqual(
            results,
            [],
        )


if __name__ == "__main__":
    unittest.main()