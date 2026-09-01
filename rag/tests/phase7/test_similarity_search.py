"""
Test pgvector semantic similarity search.

This test verifies that document chunks can be searched using
cosine distance and that results are returned in the expected
order with the required metadata.

The test uses deterministic synthetic embeddings and does not
require Ollama or BGE-M3.

Run with:

    python -m unittest rag.tests.phase7.test_similarity_search -v
"""

import unittest

from langchain_core.documents import Document

from rag.storage.vector_store import (
    delete_chunk,
    search_similar_documents,
    store_chunk,
)


EMBEDDING_DIMENSION = 1024


def make_embedding(index: int) -> list[float]:
    """Create a deterministic embedding with one active dimension."""

    embedding = [0.0] * EMBEDDING_DIMENSION
    embedding[index] = 1.0

    return embedding


class TestSimilaritySearch(unittest.TestCase):
    """Test pgvector similarity search behavior."""

    def setUp(self):
        """Create test documents and store their embeddings."""

        self.document_ids = []

        self.query_embedding = make_embedding(0)

        self.documents = [
            (
                Document(
                    page_content="Cancellation policy content.",
                    metadata={
                        "source": "test_similarity_search.pdf",
                        "page": 1,
                        "section": None,
                    },
                ),
                make_embedding(0),
            ),
            (
                Document(
                    page_content="Breakfast policy content.",
                    metadata={
                        "source": "test_similarity_search.pdf",
                        "page": 2,
                        "section": None,
                    },
                ),
                make_embedding(1),
            ),
            (
                Document(
                    page_content="Check-in policy content.",
                    metadata={
                        "source": "test_similarity_search.pdf",
                        "page": 3,
                        "section": None,
                    },
                ),
                make_embedding(2),
            ),
        ]

        for document, embedding in self.documents:
            document_id = store_chunk(chunk=document, embedding=embedding)
            self.document_ids.append(document_id)

    def tearDown(self):
        """Delete all test documents from the database."""

        for document_id in self.document_ids:
            delete_chunk(document_id)

    def test_returns_top_k_results(self):
        """Verify that the requested number of results is returned."""

        results = search_similar_documents(
            self.query_embedding,
            top_k=2,
        )

        self.assertEqual(len(results), 2)

    def test_results_are_ordered_by_distance(self):
        """Verify that results are ordered from lowest to highest distance."""

        results = search_similar_documents(
            self.query_embedding,
            top_k=3,
        )

        distances = [result["distance"] for result in results]

        self.assertEqual(distances, sorted(distances))

        self.assertEqual(
            results[0]["content"],
            "Cancellation policy content.",
        )

    def test_returns_expected_metadata(self):
        """Verify that retrieved results contain the expected metadata."""

        results = search_similar_documents(
            self.query_embedding,
            top_k=1,
        )

        result = results[0]

        self.assertIn("id", result)
        self.assertIn("content", result)
        self.assertIn("source", result)
        self.assertIn("page", result)
        self.assertIn("section", result)
        self.assertIn("distance", result)

        self.assertEqual(
            result["source"],
            "test_similarity_search.pdf",
        )
        self.assertEqual(result["page"], 1)
        self.assertIsNone(result["section"])

    def test_rejects_invalid_embedding_dimension(self):
        """Verify that an embedding with the wrong dimension is rejected."""

        invalid_embedding = [0.0] * 1023

        with self.assertRaises(ValueError):
            search_similar_documents(
                invalid_embedding,
                top_k=5,
            )

    def test_rejects_invalid_top_k(self):
        """Verify that top_k must be greater than zero."""

        with self.assertRaises(ValueError):
            search_similar_documents(
                self.query_embedding,
                top_k=0,
            )

        with self.assertRaises(ValueError):
            search_similar_documents(
                self.query_embedding,
                top_k=-1,
            )


if __name__ == "__main__":
    unittest.main()