"""
Create the PostgreSQL schema required by the RAG application.

This script:
    1. Connects to PostgreSQL without registering pgvector.
    2. Enables the pgvector extension if it is not already enabled.
    3. Calls `create_schema()` to create the RAG tables.
    4. Exits after the database schema has been created successfully.

The script does not require any manual setup in pgAdmin.

Run from the project root with:

    python -m scripts.create_chunk_table
"""

from rag.database import get_connection
from rag.schema import create_schema


def enable_pgvector() -> None:
    with get_connection(register_pgvector=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "CREATE EXTENSION IF NOT EXISTS vector;"
            )

        connection.commit()


def main() -> None:
    enable_pgvector()
    create_schema()

    print("RAG database schema created successfully.")


if __name__ == "__main__":
    main()
