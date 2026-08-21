"""
Test the document ingestion pipeline.

This test verifies two ingestion entry points:

1. ingest_documents()
   - Accepts LangChain Documents.
   - Normalizes and chunks documents.
   - Generates embeddings.
   - Stores chunks in the vector database.

2. ingest_pdf()
   - Loads a PDF through the existing load_pdf() function.
   - Passes the resulting Documents to ingest_documents().

Embedding generation, database storage, and PDF loading are mocked,
so these tests do not require Ollama, PostgreSQL, or a real PDF.

Run with:

    python -m unittest rag.tests.phase9.test_ingestion_pipeline -v
"""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from rag.ingestion_pipeline import (
    ingest_documents,
    ingest_pdf,
)


class TestIngestDocuments(unittest.TestCase):

    @patch("rag.ingestion_pipeline.store_document")
    @patch("rag.ingestion_pipeline.embed_text")
    def test_ingests_documents(
        self,
        mock_embed_text,
        mock_store_document,
    ):
        """
        Verify that Documents are normalized, chunked, embedded,
        and stored successfully.
        """

        documents = [
            Document(
                page_content="این یک سند آزمایشی برای ingestion است.",
                metadata={
                    "source": "test.pdf",
                    "page": 1,
                    "section": "Test",
                },
            )
        ]

        mock_embed_text.return_value = [0.1] * 1024
        mock_store_document.side_effect = [101]

        result = ingest_documents(documents)

        self.assertEqual(result, [101])

        mock_embed_text.assert_called_once()
        mock_store_document.assert_called_once()

        stored_document = mock_store_document.call_args.kwargs["document"]
        stored_embedding = mock_store_document.call_args.kwargs["embedding"]

        self.assertIsInstance(stored_document, Document)
        self.assertEqual(len(stored_embedding), 1024)

    def test_rejects_empty_documents(self):
        """
        Verify that an empty document collection is rejected.
        """

        with self.assertRaises(ValueError):
            ingest_documents([])


class TestIngestPdf(unittest.TestCase):

    @patch("rag.ingestion_pipeline.ingest_documents")
    @patch("rag.ingestion_pipeline.load_pdf")
    def test_loads_pdf_and_passes_documents_to_ingestion(
        self,
        mock_load_pdf,
        mock_ingest_documents,
    ):
        """
        Verify that ingest_pdf() uses the existing load_pdf()
        function and passes the loaded Documents to ingest_documents().
        """

        documents = [
            Document(
                page_content="Hotel test document.",
                metadata={
                    "source": "hotel.pdf",
                    "page": 1,
                    "section": None,
                },
            )
        ]

        mock_load_pdf.return_value = documents
        mock_ingest_documents.return_value = [101, 102]

        result = ingest_pdf("hotel.pdf")

        self.assertEqual(result, [101, 102])

        mock_load_pdf.assert_called_once_with("hotel.pdf")
        mock_ingest_documents.assert_called_once_with(documents)


if __name__ == "__main__":
    unittest.main()