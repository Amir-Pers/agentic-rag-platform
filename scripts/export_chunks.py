"""
Export all stored chunks and their metadata into a plain text file
for manual inspection (e.g. checking numbers/dates after the
reversed-digit fix).

Usage:

    python -m scripts.export_chunks
    python -m scripts.export_chunks --output scripts/output/custom_name.txt
"""

import argparse
from pathlib import Path

from rag.database import get_connection


DEFAULT_OUTPUT = Path("scripts") / "output" / "chunks_dump.txt"


def fetch_all_chunks() -> list[dict]:
    """
    Fetch every row from rag_chunks, ordered by id.
    """

    query = """
        SELECT id, content, source, page, section
        FROM rag_chunks
        ORDER BY id;
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            columns = [description[0] for description in cursor.description]
            rows = cursor.fetchall()

    return [dict(zip(columns, row)) for row in rows]


def export_chunks(output_path: Path) -> None:
    chunks = fetch_all_chunks()

    if not chunks:
        print("No chunks found in rag_chunks.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("Chunks Export\n")
        file.write("=" * 80 + "\n")
        file.write(f"Total chunks: {len(chunks)}\n\n")

        for chunk in chunks:
            file.write(f"ID: {chunk['id']}\n")
            file.write(f"Source: {chunk['source']}\n")
            file.write(f"Page: {chunk['page']}\n")
            file.write(f"Section: {chunk['section']}\n")
            file.write("-" * 80 + "\n")
            file.write("Content:\n")
            file.write(f"{chunk['content']}\n")
            file.write("=" * 80 + "\n\n")

    print(f"Exported {len(chunks)} chunks to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export all rag_chunks rows to a txt file for inspection."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output txt file path (default: {DEFAULT_OUTPUT})",
    )

    args = parser.parse_args()

    export_chunks(args.output)


if __name__ == "__main__":
    main()
    