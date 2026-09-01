"""
Export all stored chunks and their metadata into a plain text file
for manual inspection.

The export includes:
    - Chunk ID
    - Parent document ID
    - Chunk index
    - Source filename
    - Page number
    - Section
    - Content length
    - Chunk content

Chunks are ordered by document ID and chunk index so that the
original document structure is easy to inspect.

Usage:

    python -m scripts.export_chunks

    python -m scripts.export_chunks \
        --output scripts/output/custom_name.txt
"""

import argparse
from collections import Counter
from pathlib import Path

from rag.storage.database import get_connection


DEFAULT_OUTPUT = Path("scripts") / "output" / "chunks_dump.txt"


def fetch_all_chunks() -> list[dict]:
    """
    Fetch every stored chunk together with its parent document metadata.

    Returns:
        A list of dictionaries ordered by document_id and chunk_index.
    """

    query = """
        SELECT
            rc.id,
            rc.document_id,
            rc.chunk_index,
            d.name AS source,
            rc.page,
            rc.section,
            rc.content
        FROM rag_chunks rc
        JOIN documents d
            ON d.id = rc.document_id
        ORDER BY
            rc.document_id,
            rc.chunk_index;
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)

            columns = [
                description[0]
                for description in cursor.description
            ]

            rows = cursor.fetchall()

    return [
        dict(zip(columns, row))
        for row in rows
    ]


def export_chunks(output_path: Path) -> None:
    """
    Export all stored chunks into a UTF-8 text file.
    """

    chunks = fetch_all_chunks()

    if not chunks:
        print("No chunks found in rag_chunks.")
        return

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document_counts = Counter(
        chunk["source"]
        for chunk in chunks
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write("RAG CHUNKS EXPORT\n")
        file.write("=" * 100 + "\n")
        file.write(
            f"Total chunks: {len(chunks)}\n"
        )
        file.write(
            f"Total documents: {len(document_counts)}\n"
        )
        file.write("\n")

        file.write("CHUNKS PER DOCUMENT\n")
        file.write("-" * 100 + "\n")

        for source, count in sorted(
            document_counts.items()
        ):
            file.write(
                f"{source}: {count} chunks\n"
            )

        file.write("\n")
        file.write("=" * 100 + "\n\n")

        current_document_id = None

        for chunk in chunks:

            if chunk["document_id"] != current_document_id:
                current_document_id = chunk["document_id"]

                file.write("\n")
                file.write("#" * 100 + "\n")
                file.write(
                    f"DOCUMENT: {chunk['source']}\n"
                )
                file.write(
                    f"DOCUMENT ID: {chunk['document_id']}\n"
                )
                file.write(
                    f"TOTAL CHUNKS: "
                    f"{document_counts[chunk['source']]}\n"
                )
                file.write("#" * 100 + "\n\n")

            section = chunk["section"]

            if section is None:
                section = "<None>"

            content = chunk["content"] or ""

            file.write(
                f"Chunk ID: {chunk['id']}\n"
            )
            file.write(
                f"Document ID: {chunk['document_id']}\n"
            )
            file.write(
                f"Chunk Index: {chunk['chunk_index']}\n"
            )
            file.write(
                f"Source: {chunk['source']}\n"
            )
            file.write(
                f"Page: {chunk['page']}\n"
            )
            file.write(
                f"Section: {section}\n"
            )
            file.write(
                f"Content Length: {len(content)}\n"
            )

            file.write("-" * 100 + "\n")
            file.write("Content:\n")
            file.write(content)
            file.write("\n")
            file.write("=" * 100 + "\n\n")

    print(
        f"Exported {len(chunks)} chunks to: "
        f"{output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export all rag_chunks rows with document metadata "
            "to a UTF-8 text file for manual inspection."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            f"Output txt file path "
            f"(default: {DEFAULT_OUTPUT})"
        ),
    )

    args = parser.parse_args()

    export_chunks(args.output)


if __name__ == "__main__":
    main()

