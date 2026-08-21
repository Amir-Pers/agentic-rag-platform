"""
Ingest a collection of PDF documents into PostgreSQL + pgvector.

This script:
- Accepts a directory containing PDF files.
- Loads each PDF through the existing ingestion pipeline.
- Normalizes and chunks the documents.
- Generates BGE-M3 embeddings.
- Stores the chunks and embeddings in PostgreSQL + pgvector.

Usage:

    python -m scripts.ingest_documents documents/hotels
"""

import argparse
from pathlib import Path

from rag.ingestion_pipeline import ingest_pdf


def ingest_directory(directory: Path) -> None:
    """
    Ingest all PDF files found directly inside a directory.
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    if not directory.is_dir():
        raise ValueError(
            f"Expected a directory: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in: {directory}"
        )

    total_chunks = 0
    total_documents = len(pdf_files)

    print("=" * 80)
    print("Document Ingestion")
    print("=" * 80)
    print(f"Directory: {directory}")
    print(f"PDF files: {total_documents}")
    print()

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        document_ids = ingest_pdf(pdf_path)

        total_chunks += len(document_ids)

        print(f"  Chunks stored: {len(document_ids)}")
        print(f"  IDs: {document_ids}")
        print()

    print("=" * 80)
    print("Ingestion completed")
    print("=" * 80)
    print(f"PDF files processed: {total_documents}")
    print(f"Total chunks stored: {total_chunks}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into PostgreSQL + pgvector."
    )

    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing PDF documents.",
    )

    args = parser.parse_args()

    ingest_directory(args.directory)


if __name__ == "__main__":
    main()