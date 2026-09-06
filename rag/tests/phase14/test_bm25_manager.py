"""
BM25 Index Manager Tests.

These tests verify BM25 index lifecycle behavior, including index reuse,
invalidation, rebuilding, and consistency of search results.

Run with:

    python -m unittest rag.tests.phase14.test_bm25_manager -v
"""

import unittest
from unittest.mock import patch

from rag.retrieval.bm25 import BM25Index
from rag.retrieval.bm25_manager import BM25IndexManager


DOCUMENTS = [
    {
        "id": 1,
        "document_id": 1,
        "chunk_index": 0,
        "content": "Django is a Python web framework.",
    },
    {
        "id": 2,
        "document_id": 1,
        "chunk_index": 1,
        "content": "Python is useful for web development.",
    },
]


class BM25IndexManagerTests(unittest.TestCase):
    """Test BM25 index creation, reuse, invalidation, and rebuilding."""

    def test_get_index_reuses_same_index(self):
        """Reuse the same BM25 index on repeated access."""
        manager = BM25IndexManager()

        with patch(
            "rag.retrieval.bm25_manager.get_all_chunks",
            return_value=DOCUMENTS,
        ) as mock_get_all_chunks:
            first_index = manager.get_index()
            second_index = manager.get_index()

        self.assertIsInstance(first_index, BM25Index)
        self.assertIs(first_index, second_index)
        mock_get_all_chunks.assert_called_once()

    def test_invalidate_rebuilds_index(self):
        """Build a new BM25 index after invalidation."""
        manager = BM25IndexManager()

        with patch(
            "rag.retrieval.bm25_manager.get_all_chunks",
            return_value=DOCUMENTS,
        ) as mock_get_all_chunks:
            first_index = manager.get_index()

            manager.invalidate()

            second_index = manager.get_index()

        self.assertIsNot(first_index, second_index)
        self.assertEqual(mock_get_all_chunks.call_count, 2)

    def test_reused_index_returns_same_results(self):
        """Return identical results when the BM25 index is reused."""
        manager = BM25IndexManager()

        with patch(
            "rag.retrieval.bm25_manager.get_all_chunks",
            return_value=DOCUMENTS,
        ):
            first_index = manager.get_index()
            first_results = first_index.search(
                query="Python web",
                top_k=2,
            )

            second_index = manager.get_index()
            second_results = second_index.search(
                query="Python web",
                top_k=2,
            )

        self.assertIs(first_index, second_index)
        self.assertEqual(first_results, second_results)


if __name__ == "__main__":
    unittest.main()