"""
Integration tests for the PDF ingestion pipeline.

Run with:

    python -m unittest rag.tests.phase12.test_ingestion_pipeline -v
"""

import unittest
from pathlib import Path

from rag.storage.database import get_connection
from rag.storage.document_store import (
    calculate_sha256,
    get_document_by_sha256,
)
from rag.ingestion.pipeline import ingest_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HOTELS_DIR = PROJECT_ROOT / "documents" / "hotels"


class IngestionPipelineTests(unittest.TestCase):
    """Test the complete PDF ingestion pipeline."""

    @classmethod
    def setUpClass(cls):
        """Select a real hotel PDF for integration testing."""

        pdf_files = sorted(
            HOTELS_DIR.glob("*.pdf")
        )

        if not pdf_files:
            raise RuntimeError(
                f"No PDF files found in {HOTELS_DIR}"
            )

        cls.pdf_file = pdf_files[0]

    def setUp(self):
        """Remove any previous ingestion of the test document."""

        self._delete_test_document()

    def tearDown(self):
        """Clean up the document created by the test."""

        self._delete_test_document()

    @classmethod
    def _delete_test_document(cls):
        """Delete the test document and its chunks."""

        sha256 = calculate_sha256(cls.pdf_file)

        document = get_document_by_sha256(
            sha256
        )

        if document is not None:
            with get_connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        DELETE FROM documents
                        WHERE id = %s;
                        """,
                        (document["id"],),
                    )

                connection.commit()

    def test_ingest_pdf_creates_document_and_chunks(self):
        """
        Ingesting a real PDF must create a document and
        store chunks associated with that document.
        """

        chunk_ids = ingest_pdf(
            self.pdf_file
        )

        self.assertIsInstance(
            chunk_ids,
            list,
        )

        self.assertGreater(
            len(chunk_ids),
            0,
        )

        sha256 = calculate_sha256(
            self.pdf_file
        )

        document = get_document_by_sha256(
            sha256
        )

        self.assertIsNotNone(
            document
        )

        document_id = document["id"]

        self.assertGreater(
            document_id,
            0,
        )

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        id,
                        document_id,
                        chunk_index,
                        content,
                        page,
                        section
                    FROM rag_chunks
                    WHERE document_id = %s
                    ORDER BY chunk_index;
                    """,
                    (document_id,),
                )

                rows = cursor.fetchall()

        self.assertGreater(
            len(rows),
            0,
        )

        self.assertEqual(
            len(rows),
            len(chunk_ids),
        )

        chunk_indices = [
            row[2]
            for row in rows
        ]

        self.assertEqual(
            chunk_indices,
            list(range(len(rows))),
        )

        for row in rows:
            chunk_id = row[0]
            row_document_id = row[1]
            content = row[3]
            page = row[4]

            self.assertIn(
                chunk_id,
                chunk_ids,
            )

            self.assertEqual(
                row_document_id,
                document_id,
            )

            self.assertTrue(
                content.strip()
            )

            self.assertIsInstance(
                page,
                int,
            )

            self.assertGreaterEqual(
                page,
                1,
            )

    def test_ingest_pdf_is_idempotent(self):
        """
        Ingesting the same PDF twice must not create duplicate chunks.

        The second ingestion must return the same chunk IDs and the
        number of stored chunks must remain unchanged.
        """

        first_chunk_ids = ingest_pdf(
            self.pdf_file
        )

        self.assertGreater(
            len(first_chunk_ids),
            0,
        )

        sha256 = calculate_sha256(
            self.pdf_file
        )

        document = get_document_by_sha256(
            sha256
        )

        self.assertIsNotNone(
            document
        )

        document_id = document["id"]

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM rag_chunks
                    WHERE document_id = %s;
                    """,
                    (document_id,),
                )

                first_count = cursor.fetchone()[0]

        second_chunk_ids = ingest_pdf(
            self.pdf_file
        )

        self.assertEqual(
            first_chunk_ids,
            second_chunk_ids,
        )

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM rag_chunks
                    WHERE document_id = %s;
                    """,
                    (document_id,),
                )

                second_count = cursor.fetchone()[0]

        self.assertEqual(
            first_count,
            second_count,
        )

        self.assertEqual(
            first_count,
            len(first_chunk_ids),
        )


if __name__ == "__main__":
    unittest.main()