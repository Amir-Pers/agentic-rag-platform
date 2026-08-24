"""
Phase 11 - PDF Structure Investigation

This test investigates how the current hotel PDF documents are represented
after loading with PyPDFLoader. It records page-level text, existing PDF
metadata, and basic text-line characteristics so that a generic and
document-independent section extraction strategy can be designed.

The test does not modify the ingestion pipeline or database.

Run with:

    python -m unittest rag.tests.phase11.test_pdf_structure -v

The investigation report is written to:

    rag/tests/phase11/output/phase11_pdf_structure.txt
"""

from pathlib import Path
import unittest

from langchain_community.document_loaders import PyPDFLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase11_pdf_structure.txt"


class TestPDFStructure(unittest.TestCase):

    def test_investigate_pdf_structure(self):
        """
        Load every PDF in documents/hotels and record its page-level
        structure and metadata for Section Extraction investigation.
        """

        self.assertTrue(
            DOCUMENTS_DIR.exists(),
            f"Documents directory not found: {DOCUMENTS_DIR}",
        )

        pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

        self.assertTrue(
            pdf_files,
            f"No PDF files found in: {DOCUMENTS_DIR}",
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        output_lines = [
            "Phase 11 - PDF Structure Investigation",
            "=" * 80,
            f"Documents directory: {DOCUMENTS_DIR}",
            f"PDF count: {len(pdf_files)}",
            "",
        ]

        for pdf_path in pdf_files:
            output_lines.extend(
                [
                    "",
                    "#" * 80,
                    f"PDF: {pdf_path.name}",
                    f"Path: {pdf_path}",
                    "#" * 80,
                    "",
                ]
            )

            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            output_lines.append(
                f"Pages loaded: {len(documents)}"
            )
            output_lines.append("")

            for index, document in enumerate(documents, start=1):
                page_number = document.metadata.get("page")
                text = document.page_content

                output_lines.extend(
                    [
                        "-" * 80,
                        f"PAGE {index}",
                        "-" * 80,
                        f"Loader page metadata: {page_number}",
                        f"Text length: {len(text)}",
                        "",
                        "Raw metadata:",
                        repr(document.metadata),
                        "",
                        "Lines:",
                    ]
                )

                lines = text.splitlines()

                for line_number, line in enumerate(lines, start=1):
                    stripped = line.strip()

                    if not stripped:
                        continue

                    output_lines.append(
                        f"{line_number:04d}: {stripped}"
                    )

                output_lines.append("")

        OUTPUT_FILE.write_text(
            "\n".join(output_lines),
            encoding="utf-8",
        )

        print(
            f"\nPDF structure report written to: {OUTPUT_FILE}"
        )


if __name__ == "__main__":
    unittest.main()