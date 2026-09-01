"""
Integration tests for document storage and SHA-256 based deduplication.

These tests use real hotel PDF files from the project's document
directory and verify:

    - Deterministic SHA-256 calculation.
    - Lookup of documents by SHA-256.
    - Creation of document records.
    - Idempotent document registration.
    - Creation of a new document when file content changes.
    - Correct document IDs returned by the document store.

The tests intentionally use different hotel PDFs where possible
to reduce interference between test cases.

Run with:

    python -m unittest rag.tests.phase12.test_document_store -v
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from rag.storage.document_store import (
    calculate_sha256,
    create_document,
    get_document_by_sha256,
    get_or_create_document,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HOTELS_DIR = PROJECT_ROOT / "documents" / "hotels"


class TestDocumentStore(unittest.TestCase):
    """Test document-level storage using real hotel PDF files."""

    @classmethod
    def setUpClass(cls):
        """
        Load the available real hotel PDF files.

        At least five PDFs are required so that individual tests can
        use different source documents.
        """

        cls.pdf_files = sorted(
            HOTELS_DIR.glob("*.pdf")
        )

        if len(cls.pdf_files) < 5:
            raise RuntimeError(
                "At least five hotel PDF files are required in "
                f"{HOTELS_DIR}"
            )

    def test_calculate_sha256_is_deterministic(self):
        """The same PDF must always produce the same SHA-256 hash."""

        for pdf_file in self.pdf_files[:3]:
            with self.subTest(pdf=pdf_file.name):
                first_hash = calculate_sha256(
                    pdf_file
                )

                second_hash = calculate_sha256(
                    pdf_file
                )

                self.assertEqual(
                    first_hash,
                    second_hash,
                )

                self.assertEqual(
                    len(first_hash),
                    64,
                )

    def test_get_document_by_sha256_returns_none_for_unknown_hash(self):
        """An unknown SHA-256 hash must not match any document."""

        unknown_hash = "0" * 64

        document = get_document_by_sha256(
            unknown_hash
        )

        self.assertIsNone(
            document
        )

    def test_create_document_returns_document_id(self):
        """
        A modified copy of a real hotel PDF must be registered
        successfully through create_document().
        """

        source_pdf = self.pdf_files[3]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_pdf = (
                Path(temp_dir)
                / source_pdf.name
            )

            shutil.copy2(
                source_pdf,
                temp_pdf,
            )

            # Make the file content unique so its SHA-256 hash
            # cannot collide with the original hotel PDF.
            with temp_pdf.open("ab") as file:
                file.write(
                    b"\ncreate_document_test"
                )

            sha256 = calculate_sha256(
                temp_pdf
            )

            document_id = create_document(
                name=temp_pdf.name,
                sha256=sha256,
                file_path=temp_pdf,
            )

            self.assertIsInstance(
                document_id,
                int,
            )

            self.assertGreater(
                document_id,
                0,
            )

            document = get_document_by_sha256(
                sha256
            )

            self.assertIsNotNone(
                document
            )

            self.assertEqual(
                document["id"],
                document_id,
            )

            self.assertEqual(
                document["name"],
                temp_pdf.name,
            )

            self.assertEqual(
                document["sha256"],
                sha256,
            )

            self.assertEqual(
                document["file_path"],
                str(temp_pdf),
            )

    def test_get_or_create_document_creates_new_document(self):
        """A new real hotel PDF must receive a document ID."""

        source_pdf = self.pdf_files[4]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_pdf = (
                Path(temp_dir)
                / source_pdf.name
            )

            shutil.copy2(
                source_pdf,
                temp_pdf,
            )

            document_id = get_or_create_document(
                temp_pdf
            )

            self.assertIsInstance(
                document_id,
                int,
            )

            self.assertGreater(
                document_id,
                0,
            )

            sha256 = calculate_sha256(
                temp_pdf
            )

            document = get_document_by_sha256(
                sha256
            )

            self.assertIsNotNone(
                document
            )

            self.assertEqual(
                document["id"],
                document_id,
            )

    def test_get_or_create_document_reuses_existing_document(self):
        """
        Registering the same real PDF twice must return
        the same document ID.
        """

        source_pdf = self.pdf_files[2]

        first_document_id = get_or_create_document(
            source_pdf
        )

        second_document_id = get_or_create_document(
            source_pdf
        )

        self.assertIsInstance(
            first_document_id,
            int,
        )

        self.assertEqual(
            first_document_id,
            second_document_id,
        )

    def test_changed_file_content_creates_new_document(self):
        """
        A modified copy of a real hotel PDF must receive
        a different SHA-256 hash and document ID.
        """

        source_pdf = self.pdf_files[0]

        with tempfile.TemporaryDirectory() as temp_dir:
            original_pdf = (
                Path(temp_dir)
                / "original.pdf"
            )

            modified_pdf = (
                Path(temp_dir)
                / "modified.pdf"
            )

            shutil.copy2(
                source_pdf,
                original_pdf,
            )

            shutil.copy2(
                source_pdf,
                modified_pdf,
            )

            original_document_id = (
                get_or_create_document(
                    original_pdf
                )
            )

            original_hash = calculate_sha256(
                original_pdf
            )

            with modified_pdf.open("ab") as file:
                file.write(
                    b"\nmodified document content"
                )

            modified_hash = calculate_sha256(
                modified_pdf
            )

            self.assertNotEqual(
                original_hash,
                modified_hash,
            )

            modified_document_id = (
                get_or_create_document(
                    modified_pdf
                )
            )

            self.assertNotEqual(
                original_document_id,
                modified_document_id,
            )

            document = get_document_by_sha256(
                modified_hash
            )

            self.assertIsNotNone(
                document
            )

            self.assertEqual(
                document["id"],
                modified_document_id,
            )


if __name__ == "__main__":
    unittest.main()