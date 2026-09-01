"""
Ingest a collection of PDF documents into PostgreSQL + pgvector.

This script:
- Accepts a directory containing PDF files.
- Registers each PDF using SHA-256 based deduplication.
- Loads each PDF through the ingestion pipeline.
- Extracts sections and creates chunks.
- Generates BGE-M3 embeddings.
- Stores chunks and embeddings in PostgreSQL + pgvector.
- Skips duplicate chunks when a document has already been ingested.

Usage:

    python -m scripts.ingest_documents documents/hotels
"""

import argparse
from pathlib import Path

from rag.ingestion.pipeline import ingest_pdf


def ingest_directory(directory: Path) -> None:
    """
    Ingest all PDF files found directly inside a directory.

    Args:
        directory: Directory containing PDF files.

    Raises:
        FileNotFoundError: If the directory does not exist.
        ValueError: If the path is not a directory or contains
            no PDF files.
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    if not directory.is_dir():
        raise ValueError(
            f"Expected a directory: {directory}"
        )

    pdf_files = sorted(
        directory.glob("*.pdf")
    )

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

    for index, pdf_path in enumerate(
        pdf_files,
        start=1,
    ):
        print(
            f"[{index}/{total_documents}] "
            f"Processing: {pdf_path.name}"
        )

        chunk_ids = ingest_pdf(
            pdf_path
        )

        total_chunks += len(chunk_ids)

        print(
            f"  Chunks available: "
            f"{len(chunk_ids)}"
        )

        print(
            f"  Chunk IDs: {chunk_ids}"
        )

        print()

    print("=" * 80)
    print("Ingestion completed")
    print("=" * 80)
    print(
        f"PDF files processed: "
        f"{total_documents}"
    )
    print(
        f"Total chunks available: "
        f"{total_chunks}"
    )


def main() -> None:
    """
    Parse command-line arguments and ingest the PDF directory.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Ingest PDF documents into "
            "PostgreSQL + pgvector."
        )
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