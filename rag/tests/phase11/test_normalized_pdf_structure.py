"""
Phase 11 - Normalized PDF Structure Test

This test investigates the structure of real hotel PDF documents after
the current normalization pipeline has been applied.

The purpose is to determine whether page boundaries, headings, titles,
hotel names, section labels, bullet points, and other structural
patterns remain identifiable after text normalization.

No section extraction rules are applied in this test.

The investigation is intentionally language-agnostic because future
organizations and departments may contain documents that are entirely
Persian, entirely English, or multilingual.

The test reads PDF documents from:

    project-root/documents/hotels/

The generated investigation output is stored in:

    rag/tests/phase11/output/

Run with:

    python -m unittest rag.tests.phase11.test_normalized_pdf_structure -v
"""

from pathlib import Path
import unittest

from rag.ingestion.pdf_loader import (
    load_pdf,
)
from rag.core.normalization import normalize_documents


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase11_normalized_pdf_structure.txt"


class TestNormalizedPDFStructure(unittest.TestCase):
    """
    Investigate real PDF structure after text normalization.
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

    def test_normalized_pdf_structure(self):
        """
        Load and normalize a real hotel PDF, then record the resulting
        page-level text and metadata for manual structural inspection.

        The generated output is intended to help define the section
        extraction strategy in later Phase 11 tasks.
        """

        pdf_file = self.pdf_files[0]

        documents = load_pdf(pdf_file)
        normalized_documents = normalize_documents(documents)

        self.assertTrue(
            normalized_documents,
            f"Normalization returned no documents: {pdf_file.name}"
        )

        self.assertEqual(
            len(documents),
            len(normalized_documents),
            "Normalization changed the number of pages."
        )

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as output:

            output.write(
                "Phase 11 - Normalized PDF Structure\n"
            )
            output.write("=" * 80 + "\n\n")

            output.write(
                f"Documents directory: {DOCUMENTS_DIR}\n"
            )
            output.write(
                f"PDF: {pdf_file.name}\n"
            )
            output.write(
                f"Pages extracted: {len(normalized_documents)}\n\n"
            )

            for index, document in enumerate(
                normalized_documents,
                start=1,
            ):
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
                    "NORMALIZED PAGE CONTENT:\n"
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
            "Normalized investigation output file was not created."
        )

        self.assertGreater(
            OUTPUT_FILE.stat().st_size,
            0,
            "Normalized investigation output file is empty."
        )


if __name__ == "__main__":
    unittest.main()

