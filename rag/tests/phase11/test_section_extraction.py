"""
Phase 11 - PDF Section Extraction Test

This test verifies section extraction from a real multilingual PDF.

The test loads the hotel breakfast policy PDF, normalizes its content,
extracts section headings, and validates that identifiable hotel headings
are detected while non-section content is not incorrectly promoted to a
section.

The test also verifies section propagation across pages when a section
continues onto the next page.

The test does not require Ollama, PostgreSQL, embeddings, or any external
service.

Run with:

    python -m unittest rag.tests.phase11.test_section_extraction -v
"""

from pathlib import Path
import unittest

from rag.ingestion.pdf_loader import load_pdf
from rag.core.normalization import normalize_documents
from rag.ingestion.section_extraction import extract_sections


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase11_section_extraction.txt"

PDF_FILE = DOCUMENTS_DIR / "breakfast_policy.pdf"


class TestPhase11SectionExtraction(unittest.TestCase):
    """Test section extraction against the real hotel breakfast PDF."""

    @classmethod
    def setUpClass(cls):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        if not PDF_FILE.exists():
            raise FileNotFoundError(
                f"Test PDF not found: {PDF_FILE}"
            )

        documents = load_pdf(PDF_FILE)
        cls.documents = normalize_documents(documents)
        cls.sectioned_documents = extract_sections(cls.documents)

    def _write_output(self, content: str) -> None:
        OUTPUT_FILE.write_text(
            content,
            encoding="utf-8",
        )

    def test_pdf_is_loaded(self):
        """
        The expected hotel breakfast PDF must be loaded successfully.
        """

        self.assertGreater(
            len(self.documents),
            0,
            "No PDF pages were extracted.",
        )

    def test_expected_number_of_pages(self):
        """
        The test PDF currently contains three pages.
        """

        self.assertEqual(
            len(self.documents),
            3,
        )

    def test_hotel_sections_are_detected(self):
        """
        Known hotel headings should be detected as sections.
        """

        expected_sections = {
            "هتل اسپیناس پالاس — تهران، ایران )۵ ستاره(",
            "هتل پارسیان آزادی — تهران، ایران )۵ ستاره(",
            "هتل عباسی — اصفهان، ایران )۵ ستاره(",
            "هتل قصر طلایی — مشهد، ایران )۵ ستاره(",
            "هتل چمران — شیراز، ایران )۵ ستاره(",
            "هتل داریوش — کیش، ایران )۵ ستاره(",
            "هتل هیلتون استانبول — استانبول، ترکیه )۵ ستاره(",
            "هتل برج العرب — دبی، امارات متحده عربی )۷ ستاره(",
            "هتل فور سیزنز باکو — باکو، آذربایجان )۵ ستاره(",
        }

        detected_sections = {
            document.metadata.get("section")
            for document in self.sectioned_documents
            if document.metadata.get("section") is not None
        }

        missing_sections = expected_sections - detected_sections

        self.assertFalse(
            missing_sections,
            f"Expected sections were not detected: {missing_sections}",
        )

    def test_non_section_headings_are_not_used_as_sections(self):
        """
        Generic labels and introductory text must not become sections.
        """

        forbidden_sections = {
            "اطلاعات صبحانه",
            "اطلاعات صبحانه هتلها",
            "مقدمه",
            "تذکر مهم",
            "ساعت سرو، نوع صبحانه و شرایط استفاده",
        }

        detected_sections = {
            document.metadata.get("section")
            for document in self.sectioned_documents
            if document.metadata.get("section") is not None
        }

        unexpected_sections = forbidden_sections & detected_sections

        self.assertFalse(
            unexpected_sections,
            (
                "Non-section text was incorrectly detected as a section: "
                f"{unexpected_sections}"
            ),
        )

    def test_section_metadata_is_present(self):
        """
        Every processed document must contain the section metadata key.

        The value may be None when no section can be determined.
        """

        for document in self.sectioned_documents:
            self.assertIn(
                "section",
                document.metadata,
            )

    def test_section_propagates_when_page_continues_previous_section(self):
        """
        A page without a new identifiable section should retain the previous
        active section when it is clearly a continuation of that section.
        """

        page_sections = [
            document.metadata.get("section")
            for document in self.sectioned_documents
        ]

        self.assertEqual(
            len(page_sections),
            3,
        )

        # Page 2 and page 3 should not lose section information simply
        # because the previous hotel's content continues across pages.
        self.assertIsNotNone(page_sections[0])
        self.assertIsNotNone(page_sections[1])
        self.assertIsNotNone(page_sections[2])

    def test_output_contains_page_and_section_information(self):
        """
        Store the extracted structure for manual inspection.

        This output is intentionally kept in the Phase 11 output directory
        because section extraction is still being investigated.
        """

        lines = [
            "Phase 11 - PDF Section Extraction",
            "=" * 80,
            "",
            f"Documents directory: {DOCUMENTS_DIR}",
            f"PDF: {PDF_FILE.name}",
            f"Pages extracted: {len(self.sectioned_documents)}",
            "",
        ]

        for index, document in enumerate(
            self.sectioned_documents,
            start=1,
        ):
            lines.extend([
                "=" * 80,
                f"DOCUMENT INDEX: {index}",
                "-" * 80,
                f"source: {document.metadata.get('source')}",
                f"page: {document.metadata.get('page')}",
                f"section: {document.metadata.get('section')}",
                f"text_length: {len(document.page_content)}",
                "",
                "PAGE CONTENT:",
                "-" * 80,
                document.page_content,
                "",
            ])

        self._write_output("\n".join(lines))

        self.assertTrue(
            OUTPUT_FILE.exists(),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)