"""
Phase 11 - PDF Structure Investigation Test

This test investigates how the current PDF loading pipeline exposes
document structure, page boundaries, metadata, and extracted text.

The test does not attempt to identify sections or headings yet.
Its purpose is to create a baseline from a real hotel PDF document so
that the section extraction strategy can be designed based on the
actual structure of the documents.

The investigation is intentionally language-agnostic because future
organizations and departments may contain documents that are entirely
Persian, entirely English, or multilingual.

The test reads PDF documents from:

    project-root/documents/hotels/

The generated investigation output is stored in:

    rag/tests/phase11/output/

Run with:

    python -m unittest rag.tests.phase11.test_pdf_structure_investigation -v
"""

from pathlib import Path
import unittest

from rag.ingestion.pdf_loader import load_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase11_pdf_structure_investigation.txt"


class TestPDFStructureInvestigation(unittest.TestCase):
    """
    Investigate the structure of a real hotel PDF after extraction.
    """

    @classmethod
    def setUpClass(cls):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        if not DOCUMENTS_DIR.exists():
            raise FileNotFoundError(
                f"Hotel documents directory not found: {DOCUMENTS_DIR}"
            )

        cls.pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

        if not cls.pdf_files:
            raise FileNotFoundError(
                f"No PDF documents found in: {DOCUMENTS_DIR}"
            )

    def test_pdf_structure_investigation(self):
        """
        Load a real hotel PDF and record page-level text and metadata.

        The generated output is intended for manual inspection.
        No section-detection rules are asserted in this test.
        """

        pdf_file = self.pdf_files[0]

        documents = load_pdf(pdf_file)

        self.assertTrue(
            documents,
            f"PDF loading returned no documents: {pdf_file.name}"
        )

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as output:

            output.write(
                "Phase 11 - PDF Structure Investigation\n"
            )
            output.write("=" * 80 + "\n\n")

            output.write(
                f"Documents directory: {DOCUMENTS_DIR}\n"
            )
            output.write(
                f"PDF: {pdf_file.name}\n"
            )
            output.write(
                f"Pages extracted: {len(documents)}\n\n"
            )

            for index, document in enumerate(documents, start=1):
                metadata = document.metadata

                output.write(
                    "=" * 80 + "\n"
                )
                output.write(
                    f"DOCUMENT INDEX: {index}\n"
                )
                output.write(
                    "-" * 80 + "\n"
                )

                output.write(
                    f"source: {metadata.get('source')}\n"
                )
                output.write(
                    f"page: {metadata.get('page')}\n"
                )
                output.write(
                    f"section: {metadata.get('section')!r}\n"
                )

                output.write(
                    f"text_length: {len(document.page_content)}\n"
                )

                output.write(
                    "\n"
                )
                output.write(
                    "PAGE CONTENT:\n"
                )
                output.write(
                    "-" * 80 + "\n"
                )
                output.write(
                    document.page_content
                )
                output.write(
                    "\n\n"
                )

        self.assertTrue(
            OUTPUT_FILE.exists(),
            "Investigation output file was not created."
        )

        self.assertGreater(
            OUTPUT_FILE.stat().st_size,
            0,
            "Investigation output file is empty."
        )


if __name__ == "__main__":
    unittest.main()

