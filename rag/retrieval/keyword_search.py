from rag.retrieval.bm25 import retrieve_bm25
from rag.retrieval.fts import retrieve_fts


SUPPORTED_ENGINES = {
    "fts",
    "bm25",
}


def retrieve_keyword(
    query: str,
    top_k: int = 5,
    engine: str = "bm25",
) -> list[dict]:
    """
    Retrieve document chunks using the selected keyword search engine.

    Supported engines:
        - fts
        - bm25

    Args:
        query:
            User's lexical search query.

        top_k:
            Maximum number of chunks to return.

        engine:
            Keyword search engine to use.

    Returns:
        A list of retrieved chunks using the common
        keyword retrieval result format.

    Raises:
        ValueError:
            If the engine is unsupported.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0"
        )

    if engine not in SUPPORTED_ENGINES:
        raise ValueError(
            f"Unsupported keyword search engine: {engine}"
        )

    if engine == "fts":
        return retrieve_fts(
            query=query,
            top_k=top_k,
        )

    return retrieve_bm25(
        query=query,
        top_k=top_k,
    )