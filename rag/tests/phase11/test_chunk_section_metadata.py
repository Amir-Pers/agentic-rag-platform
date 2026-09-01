"""
Phase 11 - Chunk Section Metadata Test

Verifies that section metadata detected by section extraction survives
the chunking stage.

Pipeline under test:

    PDF
      ↓
    load_pdf()
      ↓
    extract_sections()
      ↓
    split_documents()
      ↓
    chunks with metadata["section"]

Run with:

    python -m unittest rag.tests.phase11.test_chunk_section_metadata -v
"""

from pathlib import Path
import unittest

from rag.ingestion.chunking import split_documents
from rag.ingestion.pdf_loader import load_pdf
from rag.ingestion.section_extraction import extract_sections


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"

PDF_FILE = DOCUMENTS_DIR / "abbasi.pdf"


class TestPhase11ChunkSectionMetadata(unittest.TestCase):
    """Verify section metadata survives from pages into chunks."""

    @classmethod
    def setUpClass(cls):
        if not PDF_FILE.exists():
            raise FileNotFoundError(
                f"Test PDF not found: {PDF_FILE}"
            )

        documents = load_pdf(PDF_FILE)
        sectioned_documents = extract_sections(documents)

        cls.chunks = split_documents(sectioned_documents)

    def test_chunks_are_created(self):
        """The PDF should produce at least one chunk."""

        self.assertGreater(
            len(self.chunks),
            0,
            "No chunks were created.",
        )

    def test_section_metadata_exists_on_chunks(self):
        """
        Every chunk must contain the section metadata key.

        The value may be None when no section can be identified.
        """

        for chunk in self.chunks:
            self.assertIn(
                "section",
                chunk.metadata,
            )

    def test_known_sections_reach_chunks(self):
        """
        Sections detected inside the PDF should survive into chunks.
        """

        expected_sections = {
            "شرایط لغو رزرو",
            "قوانین و مقررات هتل",
            "ضوابط ورود و خروج",
        }

        actual_sections = {
            chunk.metadata.get("section")
            for chunk in self.chunks
            if chunk.metadata.get("section") is not None
        }

        missing_sections = expected_sections - actual_sections

        self.assertFalse(
            missing_sections,
            (
                "The following sections did not survive into chunks: "
                f"{missing_sections}"
            ),
        )

    def test_chunks_keep_page_metadata(self):
        """
        Section extraction and chunking must preserve the original
        page metadata.
        """

        for chunk in self.chunks:
            self.assertIn(
                "page",
                chunk.metadata,
            )

            self.assertIsNotNone(
                chunk.metadata.get("page"),
            )

    def test_chunks_keep_source_metadata(self):
        """
        Chunks must retain the original source metadata.
        """

        for chunk in self.chunks:
            self.assertIn(
                "source",
                chunk.metadata,
            )

            self.assertEqual(
                chunk.metadata["source"],
                PDF_FILE.name,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)