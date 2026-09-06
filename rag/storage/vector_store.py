"""
Vector storage and similarity search utilities.

This module stores chunk-level embeddings in PostgreSQL/pgvector
and retrieves semantically similar chunks.

Document metadata such as the source filename is resolved through
the documents table using document_id.
"""

from langchain_core.documents import Document
from pgvector import Vector

from rag.storage.database import get_connection
from rag.core.config import EMBEDDING_DIMENSION


def store_chunk(
    document: Document,
    embedding: list[float],
    chunk_index: int,
) -> int:
    """
    Store a document chunk and its embedding in PostgreSQL.

    The parent document is identified through the ``document_id``
    stored in the LangChain document metadata.

    Args:
        document: Chunk to store.
        embedding: Vector embedding for the chunk.
        chunk_index: Zero-based position of the chunk within
            its parent document.

    Returns:
        The database ID of the inserted chunk.

    Raises:
        ValueError: If required metadata is missing, the embedding
            dimension is invalid, or chunk_index is negative.
    """

    required_metadata = {
        "document_id",
        "source",
        "page",
        "section",
    }

    if not required_metadata.issubset(document.metadata):
        missing = required_metadata - set(document.metadata)

        raise ValueError(
            f"Missing required metadata: {', '.join(sorted(missing))}"
        )

    document_id = document.metadata["document_id"]

    if not isinstance(document_id, int) or document_id <= 0:
        raise ValueError(
            "document_id must be a positive integer."
        )

    if not isinstance(chunk_index, int) or chunk_index < 0:
        raise ValueError(
            "chunk_index must be a non-negative integer."
        )

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension "
            f"{EMBEDDING_DIMENSION}, got {len(embedding)}"
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO rag_chunks (
                    document_id,
                    chunk_index,
                    content,
                    page,
                    section,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    document_id,
                    chunk_index,
                    document.page_content,
                    document.metadata["page"],
                    document.metadata["section"],
                    embedding,
                ),
            )

            row = cursor.fetchone()

        connection.commit()

    return row[0]


def get_chunk(chunk_id: int):
    """
    Retrieve a stored chunk by its database ID.

    Args:
        chunk_id: Database ID of the chunk.

    Returns:
        The stored chunk row, or None if it does not exist.
    """

    if chunk_id <= 0:
        raise ValueError(
            "chunk_id must be greater than 0."
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    rc.id,
                    rc.document_id,
                    rc.chunk_index,
                    rc.content,
                    d.name AS source,
                    rc.page,
                    rc.section,
                    rc.embedding
                FROM rag_chunks rc
                JOIN documents d
                    ON d.id = rc.document_id
                WHERE rc.id = %s;
                """,
                (chunk_id,),
            )

            return cursor.fetchone()


def delete_chunk(chunk_id: int) -> None:
    """
    Delete a single stored chunk.

    Args:
        chunk_id: Database ID of the chunk.
    """

    if chunk_id <= 0:
        raise ValueError(
            "chunk_id must be greater than 0."
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM rag_chunks
                WHERE id = %s;
                """,
                (chunk_id,),
            )

        connection.commit()


def delete_document(document_id: int) -> None:
    """
    Delete a document and all of its chunks.

    The database schema uses ON DELETE CASCADE, so deleting the
    document automatically removes its associated chunks.

    Args:
        document_id: Database ID of the document.
    """

    if document_id <= 0:
        raise ValueError(
            "document_id must be greater than 0."
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM documents
                WHERE id = %s;
                """,
                (document_id,),
            )

        connection.commit()


def search_similar_documents(
    embedding: list[float],
    top_k: int = 5,
) -> list[dict]:
    """
    Search for the most semantically similar document chunks.

    Similarity is calculated using pgvector cosine distance.

    The source filename is resolved from the documents table.

    Args:
        embedding: Query embedding vector.
        top_k: Maximum number of chunks to return.

    Returns:
        A list of retrieved chunks ordered by cosine distance.

    Raises:
        ValueError: If the embedding dimension or top_k is invalid.
    """

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension "
            f"{EMBEDDING_DIMENSION}, got {len(embedding)}"
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0"
        )

    query_vector = Vector(embedding)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    rc.id,
                    rc.document_id,
                    rc.chunk_index,
                    rc.content,
                    d.name AS source,
                    rc.page,
                    rc.section,
                    rc.embedding <=> %s AS distance
                FROM rag_chunks rc
                JOIN documents d
                    ON d.id = rc.document_id
                ORDER BY rc.embedding <=> %s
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
            "document_id": row[1],
            "chunk_index": row[2],
            "content": row[3],
            "source": row[4],
            "page": row[5],
            "section": row[6],
            "distance": row[7],
        }
        for row in rows
    ]


def get_chunks_by_document_id(document_id: int) -> list[dict]:
    """
    Retrieve all stored chunks belonging to a document.

    Args:
        document_id: Database ID of the parent document.

    Returns:
        A list of chunk metadata dictionaries ordered by
        chunk_index.

    Raises:
        ValueError: If document_id is not a positive integer.
    """

    if not isinstance(document_id, int) or document_id <= 0:
        raise ValueError(
            "document_id must be a positive integer."
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    document_id,
                    chunk_index,
                    content,
                    page,
                    section
                FROM rag_chunks
                WHERE document_id = %s
                ORDER BY chunk_index;
                """,
                (document_id,),
            )

            rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "document_id": row[1],
            "chunk_index": row[2],
            "content": row[3],
            "page": row[4],
            "section": row[5],
        }
        for row in rows
    ]


def get_all_chunks() -> list[dict]:
    """
    Retrieve all stored chunks required for lexical retrieval.

    Returns:
        A list of all stored chunks containing complete metadata,
        ordered deterministically by document_id and chunk_index.
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    rc.id,
                    rc.document_id,
                    rc.chunk_index,
                    rc.content,
                    d.name AS source,
                    rc.page,
                    rc.section
                FROM rag_chunks rc
                JOIN documents d
                    ON d.id = rc.document_id
                ORDER BY rc.document_id, rc.chunk_index;
                """
            )

            rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "document_id": row[1],
            "chunk_index": row[2],
            "content": row[3],
            "source": row[4],
            "page": row[5],
            "section": row[6],
        }
        for row in rows
    ]


def get_chunks_version() -> tuple[int, int]:
    """
    Return a lightweight fingerprint of the chunk corpus state.

    Used to detect whether an in-memory BM25 index is stale,
    without loading the full corpus. Changes whenever chunks
    are inserted or deleted.

    Returns:
        A (count, max_id) tuple.
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM rag_chunks;"
            )

            row = cursor.fetchone()

    return (row[0], row[1])