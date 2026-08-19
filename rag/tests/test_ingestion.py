from pathlib import Path

from unittest import TestCase
from langchain_core.documents import Document

from rag.ingestion import (
    load_pdf,
    normalize_text,
    normalize_documents,
    split_documents,
)


DOCUMENTS_DIR = Path(__file__).resolve().parents[2] / "documents" / "hotels"


class NormalizeTextTests(TestCase):

    def test_normalize_text_returns_normalized_unicode(self):
        text = "ﻳﻚ"
        normalized = normalize_text(text)

        self.assertEqual(normalized, "یک")


class NormalizeDocumentsTests(TestCase):

    def test_normalize_documents_preserves_metadata(self):
        documents = [
            Document(
                page_content="ﻳﻚ",
                metadata={
                    "source": "test.pdf",
                    "page": 0,
                },
            )
        ]

        normalized_documents = normalize_documents(documents)

        self.assertEqual(len(normalized_documents), 1)
        self.assertEqual(normalized_documents[0].page_content, "یک")
        self.assertEqual(
            normalized_documents[0].metadata,
            {
                "source": "test.pdf",
                "page": 0,
            },
        )

    def test_normalize_loaded_pdf_documents(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)
        normalized_documents = normalize_documents(documents)

        self.assertEqual(len(normalized_documents), len(documents))

        for document in normalized_documents:
            self.assertIsInstance(document, Document)
            self.assertTrue(document.page_content.strip())
            self.assertEqual(
                set(document.metadata.keys()),
                {"source", "page", "section"},
            )


class LoadPdfTests(TestCase):

    def test_load_existing_pdf(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)

        self.assertGreater(len(documents), 0)

        for document in documents:
            self.assertIsInstance(document, Document)
            self.assertTrue(document.page_content.strip())

    def test_pdf_contains_source_metadata(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)

        for document in documents:
            self.assertIn("source", document.metadata)
            self.assertEqual(
                document.metadata["source"],
                "cancellation_policy.pdf",
            )

    def test_pdf_contains_page_metadata(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)

        for index, document in enumerate(documents, start=1):
            self.assertIn("page", document.metadata)
            self.assertEqual(document.metadata["page"], index)

    def test_pdf_contains_section_metadata(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)

        for document in documents:
            self.assertIn("section", document.metadata)
            self.assertIsNone(document.metadata["section"])

    def test_pdf_contains_only_standard_metadata(self):
        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)

        expected_keys = {"source", "page", "section"}

        for document in documents:
            self.assertEqual(set(document.metadata.keys()), expected_keys)


    def test_missing_pdf_raises_file_not_found(self):
        pdf_path = DOCUMENTS_DIR / "does_not_exist.pdf"

        with self.assertRaises(FileNotFoundError):
            load_pdf(pdf_path)

    def test_non_pdf_file_raises_value_error(self):
        file_path = DOCUMENTS_DIR / "not_a_pdf.txt"

        with self.assertRaises(ValueError):
            load_pdf(file_path)


class SplitDocumentsTests(TestCase):

    def test_split_documents_creates_chunks(self):
        documents = [
            Document(
                page_content="This is a long text. " * 100,
                metadata={
                    "source": "test.pdf",
                    "page": 0,
                },
            )
        ]

        chunks = split_documents(documents)

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertIsInstance(chunk, Document)
            self.assertTrue(chunk.page_content.strip())

    def test_split_documents_preserves_metadata(self):
        documents = [
            Document(
                page_content="This is a long text. " * 100,
                metadata={
                    "source": "test.pdf",
                    "page": 3,
                },
            )
        ]

        chunks = split_documents(documents)

        for chunk in chunks:
            self.assertEqual(chunk.metadata["source"], "test.pdf")
            self.assertEqual(chunk.metadata["page"], 3)