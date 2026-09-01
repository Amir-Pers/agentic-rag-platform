"""
Test the semantic retrieval orchestration layer.

This test verifies that a user query is embedded, the resulting
embedding is passed to the vector store, and retrieved results
are returned correctly.

It also verifies validation of empty queries and invalid top_k
values.

The test mocks the embedding service and vector store, so it does
not require Ollama or PostgreSQL.

Run with:

    python -m unittest rag.tests.phase7.test_retrieval -v
"""

import unittest
from unittest.mock import patch

from rag.retrieval.semantic_search import retrieve_semantic


class TestRetrieve(unittest.TestCase):
    """Test the semantic retrieval orchestration."""

    @patch("rag.retrieval.search_similar_documents")
    @patch("rag.retrieval.embed_text")
    def test_retrieve_embeds_query_and_searches(
        self,
        mock_embed_text,
        mock_search_similar_documents,
    ):
        """Verify that the query is embedded and passed to vector search."""

        query = "شرایط لغو رزرو چیست؟"
        query_embedding = [0.1] * 1024

        expected_results = [
            {
                "id": 1,
                "content": "Cancellation policy content.",
                "source": "cancellation_policy.pdf",
                "page": 2,
                "section": None,
                "distance": 0.18,
            }
        ]

        mock_embed_text.return_value = query_embedding
        mock_search_similar_documents.return_value = expected_results

        results = retrieve_semantic(
            query,
            top_k=5,
        )

        mock_embed_text.assert_called_once_with(query)

        mock_search_similar_documents.assert_called_once_with(
            query_embedding,
            top_k=5,
        )

        self.assertEqual(results, expected_results)

    def test_rejects_empty_query(self):
        """Verify that an empty query is rejected."""

        with self.assertRaises(ValueError):
            retrieve_semantic("")

    def test_rejects_whitespace_only_query(self):
        """Verify that a whitespace-only query is rejected."""

        with self.assertRaises(ValueError):
            retrieve_semantic("   ")

    def test_rejects_invalid_top_k(self):
        """Verify that top_k must be greater than zero."""

        with self.assertRaises(ValueError):
            retrieve_semantic(
                "شرایط لغو رزرو چیست؟",
                top_k=0,
            )

        with self.assertRaises(ValueError):
            retrieve_semantic(
                "شرایط لغو رزرو چیست؟",
                top_k=-1,
            )


if __name__ == "__main__":
    unittest.main()