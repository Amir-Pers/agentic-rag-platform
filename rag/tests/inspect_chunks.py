"""
Run with:

    python -m rag.tests.inspect_chunks 
"""
from pathlib import Path

from rag.chunking import split_documents
from rag.ingestion import (
    load_pdf,
    normalize_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "hotels"
OUTPUT_FILE = Path(__file__).resolve().parent / "chunk_inspection.txt"


def inspect_documents():
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DOCUMENTS_DIR}"
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        output.write("HOTEL RAG - CHUNK INSPECTION\n")
        output.write("=" * 80 + "\n\n")

        for pdf_path in pdf_files:
            documents = load_pdf(pdf_path)
            documents = normalize_documents(documents)
            chunks = split_documents(documents)

            output.write("=" * 80 + "\n")
            output.write(f"DOCUMENT: {pdf_path.name}\n")
            output.write("=" * 80 + "\n\n")

            output.write(f"Pages: {len(documents)}\n")
            output.write(f"Chunks: {len(chunks)}\n\n")

            for index, chunk in enumerate(chunks, start=1):
                output.write("-" * 80 + "\n")
                output.write(f"CHUNK {index}\n")
                output.write("-" * 80 + "\n\n")

                output.write("Metadata:\n")
                output.write(f"{chunk.metadata}\n\n")

                output.write("Length:\n")
                output.write(f"{len(chunk.page_content)} characters\n\n")

                output.write("Content:\n")
                output.write(chunk.page_content.strip())
                output.write("\n\n")


if __name__ == "__main__":
    inspect_documents()
    print(f"Chunk inspection written to: {OUTPUT_FILE}")