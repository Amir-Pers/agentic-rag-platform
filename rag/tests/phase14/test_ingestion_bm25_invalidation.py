"""
Ingestion BM25 Invalidation Tests.

These tests verify that successful ingestion invalidates the BM25 index
once, while invalid or failed ingestion does not invalidate the index.

Run with:

    python -m unittest rag.tests.phase14.test_ingestion_bm25_invalidation -v
"""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from rag.ingestion.pipeline import ingest_documents


class IngestionBM25InvalidationTests(unittest.TestCase):
    """Test BM25 invalidation during document ingestion."""

    def _build_documents(self, count=2):
        """Build sample documents with valid document metadata."""
        return [
            Document(
                page_content=f"Sample document content {index}.",
                metadata={
                    "document_id": 1,
                    "source": "sample.pdf",
                    "page": index + 1,
                    "section": "Introduction",
                },
            )
            for index in range(count)
        ]

    @patch("rag.ingestion.pipeline.invalidate_bm25_index")
    @patch("rag.ingestion.pipeline.store_chunk")
    @patch("rag.ingestion.pipeline.get_embedding_provider")
    @patch("rag.ingestion.pipeline.split_documents")
    @patch("rag.ingestion.pipeline.extract_sections")
    def test_successful_ingestion_invalidates_bm25_once(
        self,
        mock_extract_sections,
        mock_split_documents,
        mock_get_embedding_provider,
        mock_store_chunk,
        mock_invalidate_bm25_index,
    ):
        """Invalidate BM25 exactly once after successful ingestion."""
        documents = self._build_documents(count=3)

        mock_extract_sections.return_value = documents
        mock_split_documents.return_value = documents

        mock_embedding_provider = mock_get_embedding_provider.return_value
        mock_embedding_provider.embed_text.return_value = [0.1] * 1024

        mock_store_chunk.side_effect = [101, 102, 103]

        stored_ids = ingest_documents(documents)

        self.assertEqual(stored_ids, [101, 102, 103])
        mock_store_chunk.assert_called()
        mock_invalidate_bm25_index.assert_called_once()

    @patch("rag.ingestion.pipeline.invalidate_bm25_index")
    def test_empty_documents_do_not_invalidate_bm25(self, mock_invalidate_bm25_index):
        """Do not invalidate BM25 when ingestion input is empty."""
        with self.assertRaises(ValueError):
            ingest_documents([])

        mock_invalidate_bm25_index.assert_not_called()

    @patch("rag.ingestion.pipeline.invalidate_bm25_index")
    @patch("rag.ingestion.pipeline.store_chunk")
    @patch("rag.ingestion.pipeline.get_embedding_provider")
    @patch("rag.ingestion.pipeline.split_documents")
    @patch("rag.ingestion.pipeline.extract_sections")
    def test_failed_ingestion_does_not_invalidate_bm25(
        self,
        mock_extract_sections,
        mock_split_documents,
        mock_get_embedding_provider,
        mock_store_chunk,
        mock_invalidate_bm25_index,
    ):
        """Do not invalidate BM25 when chunk storage fails."""
        documents = self._build_documents(count=2)

        mock_extract_sections.return_value = documents
        mock_split_documents.return_value = documents

        mock_embedding_provider = mock_get_embedding_provider.return_value
        mock_embedding_provider.embed_text.return_value = [0.1] * 1024

        mock_store_chunk.side_effect = RuntimeError(
            "Database error"
        )

        with self.assertRaises(RuntimeError):
            ingest_documents(documents)

        mock_invalidate_bm25_index.assert_not_called()


if __name__ == "__main__":
    unittest.main()