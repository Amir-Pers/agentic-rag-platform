from rag.storage.database import get_connection


def retrieve_fts(
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve document chunks using PostgreSQL Full-Text Search.

    PostgreSQL's ``simple`` text-search configuration is used
    for the current Persian MVP corpus.

    Args:
        query: User's lexical search query.
        top_k: Maximum number of chunks to return.

    Returns:
        A list of chunks ordered by descending FTS relevance score.

    Raises:
        ValueError: If the query is empty or top_k is invalid.
    """

    if not query or not query.strip():
        raise ValueError(
            "Query cannot be empty"
        )

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0"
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
                    ts_rank_cd(
                        rc.search_vector,
                        plainto_tsquery('simple', %s)
                    ) AS score
                FROM rag_chunks rc
                JOIN documents d
                    ON d.id = rc.document_id
                WHERE rc.search_vector @@
                    plainto_tsquery('simple', %s)
                ORDER BY
                    score DESC,
                    rc.document_id,
                    rc.chunk_index
                LIMIT %s;
                """,
                (
                    query,
                    query,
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
            "score": row[7],
        }
        for row in rows
    ]