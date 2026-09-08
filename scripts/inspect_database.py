"""
Run with:
    python scripts/inspect_database.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import get_connection


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "database_inspection.txt"


def inspect_tables():
    query = """
        SELECT
            table_schema,
            table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
        ORDER BY table_name;
    """

    lines = []

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)

            for schema, table in cursor.fetchall():
                lines.append(f"{schema}.{table}")

    return lines


def inspect_columns():
    query = """
        SELECT
            table_name,
            column_name,
            data_type,
            is_nullable
        FROM information_schema.columns
        WHERE table_schema = 'public'
        ORDER BY
            table_name,
            ordinal_position;
    """

    lines = []

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)

            current_table = None

            for table, column, data_type, nullable in cursor.fetchall():

                if table != current_table:
                    lines.append("")
                    lines.append(f"TABLE: {table}")
                    lines.append("-" * 50)
                    current_table = table

                lines.append(
                    f"{column:<20} "
                    f"{data_type:<25} "
                    f"nullable={nullable}"
                )

    return lines


def main():
    output_lines = []

    output_lines.append("=" * 60)
    output_lines.append("DATABASE TABLES")
    output_lines.append("=" * 60)

    output_lines.extend(inspect_tables())

    output_lines.append("")
    output_lines.append("=" * 60)
    output_lines.append("DATABASE COLUMNS")
    output_lines.append("=" * 60)

    output_lines.extend(inspect_columns())

    output = "\n".join(output_lines)

    # Print to terminal
    print(output)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save output to file
    OUTPUT_FILE.write_text(output, encoding="utf-8")

    print()
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()