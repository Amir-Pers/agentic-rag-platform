"""
Test the complete real embedding and vector storage pipeline.

This test:
- Loads a real hotel PDF.
- Normalizes and chunks the document.
- Generates a real BGE-M3 embedding.
- Stores the chunk and embedding in PostgreSQL + pgvector.
- Retrieves the stored record.
- Verifies content, metadata, and embedding dimension.
- Deletes the test record.
- Verifies that the record was deleted.

Run with:

    python -m unittest rag.tests.test_real_embedding -v
"""

import unittest
from pathlib import Path

from rag.chunking import split_documents
from rag.ingestion import (
    load_pdf,
    normalize_documents,
)
from rag.embedding import embed_text
from rag.vector_store import (
    store_document,
    get_document,
    delete_document,
)


DOCUMENTS_DIR = Path(__file__).resolve().parents[2] / "documents" / "hotels"


class RealEmbeddingTests(unittest.TestCase):

    def test_real_chunk_embedding_store_get_and_delete(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        # Load and process a real hotel document.
        documents = load_pdf(pdf_path)
        documents = normalize_documents(documents)
        chunks = split_documents(documents)

        self.assertGreater(len(chunks), 0)

        chunk = chunks[0]

        # Generate a real BGE-M3 embedding.
        embedding = embed_text(chunk.page_content)

        self.assertIsInstance(embedding, list)
        self.assertEqual(len(embedding), 1024)

        # Store the real chunk and embedding.
        document_id = store_document(
            document=chunk,
            embedding=embedding,
        )

        self.assertIsInstance(document_id, int)
        self.assertGreater(document_id, 0)

        try:
            # Retrieve the stored record.
            row = get_document(document_id)

            self.assertIsNotNone(row)

            self.assertEqual(row[0], document_id)
            self.assertEqual(row[1], chunk.page_content)
            self.assertEqual(row[2], chunk.metadata["source"])
            self.assertEqual(row[3], chunk.metadata["page"])
            self.assertEqual(row[4], chunk.metadata["section"])

            # Verify the pgvector embedding.
            embedding_from_db = row[5]

            self.assertEqual(
                embedding_from_db.dimensions(),
                1024,
            )

        finally:
            # Always clean up the test record.
            delete_document(document_id)

        # Verify that the record was deleted.
        self.assertIsNone(get_document(document_id))


if __name__ == "__main__":
    unittest.main()