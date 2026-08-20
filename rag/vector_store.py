from langchain_core.documents import Document
from pgvector import Vector

from rag.database import get_connection


def store_document(document: Document, embedding: list[float]) -> int:
    """
    Store a document chunk and its embedding in PostgreSQL.

    Returns:
        The database ID of the inserted chunk.
    """

    required_metadata = {"source", "page", "section"}

    if not required_metadata.issubset(document.metadata):
        missing = required_metadata - set(document.metadata)
        raise ValueError(
            f"Missing required metadata: {', '.join(sorted(missing))}"
        )

    if len(embedding) != 1024:
        raise ValueError(
            f"Expected embedding dimension 1024, got {len(embedding)}"
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO rag_chunks (
                    content,
                    source,
                    page,
                    section,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    document.page_content,
                    document.metadata["source"],
                    document.metadata["page"],
                    document.metadata["section"],
                    embedding,
                ),
            )

            row = cursor.fetchone()

        connection.commit()

    return row[0]


def get_document(document_id: int):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    content,
                    source,
                    page,
                    section,
                    embedding
                FROM rag_chunks
                WHERE id = %s;
                """,
                (document_id,),
            )

            return cursor.fetchone()


def delete_document(document_id: int) -> None:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM rag_chunks
                WHERE id = %s;
                """,
                (document_id,),
            )

        connection.commit()


def search_similar_documents(embedding: list[float], top_k: int = 5) -> list[dict]:
    """
    Search for the most semantically similar document chunks.

    Returns:
        A list of retrieved chunks ordered by cosine distance.
    """

    if len(embedding) != 1024:
        raise ValueError(
            f"Expected embedding dimension 1024, got {len(embedding)}"
        )

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    query_vector = Vector(embedding)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    content,
                    source,
                    page,
                    section,
                    embedding <=> %s AS distance
                FROM rag_chunks
                ORDER BY embedding <=> %s
                LIMIT %s;
                """,
                (
                    query_vector,
                    query_vector,
                    top_k,
                ),
            )

            rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "content": row[1],
            "source": row[2],
            "page": row[3],
            "section": row[4],
            "distance": row[5],
        }
        for row in rows
    ]