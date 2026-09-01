"""
Create the PostgreSQL schema required by the RAG application.

This script:
    1. Connects to PostgreSQL without registering pgvector.
    2. Enables the pgvector extension if it is not already enabled.
    3. Creates the documents table.
    4. Creates the rag_chunks table.
    5. Creates the required database indexes.

The script does not require any manual setup in pgAdmin.

Run with:

    python -m scripts.create_rag_schema
"""

from rag.storage.database import get_connection
from rag.storage.schema import create_schema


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
