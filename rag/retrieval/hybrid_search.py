from rag.retrieval.keyword_search import retrieve_keyword
from rag.retrieval.semantic_search import retrieve_semantic
from rag.retrieval.score_fusion import fuse_retrieval_results


def retrieve_hybrid(
    query: str,
    candidate_top_k: int = 10,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
) -> list[dict]:
    """
    Retrieve and rank document chunks using hybrid search.

    Hybrid retrieval combines:
        - Semantic retrieval using vector similarity.
        - Keyword retrieval using BM25 or PostgreSQL FTS.
        - Weighted score fusion of both retrieval signals.

    The returned results form the candidate pool for the
    optional reranking stage.

    Args:
        query:
            User's search query.

        candidate_top_k:
            Maximum number of candidates returned by hybrid search.

        semantic_top_k:
            Number of candidates retrieved from semantic search.

        keyword_top_k:
            Number of candidates retrieved from keyword search.

        keyword_engine:
            Keyword search engine.
            Supported values:
                - "bm25"
                - "fts"

        semantic_weight:
            Weight assigned to semantic relevance.

        keyword_weight:
            Weight assigned to keyword relevance.

    Returns:
        A list of hybrid-ranked candidate chunks ordered by
        descending hybrid score.

    Raises:
        ValueError:
            If the query or any retrieval parameter is invalid.
    """

    # ---------------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------------

    if not query or not query.strip():
        raise ValueError(
            "Query cannot be empty"
        )

    if (
        not isinstance(candidate_top_k, int)
        or candidate_top_k <= 0
    ):
        raise ValueError(
            "candidate_top_k must be greater than 0"
        )

    if (
        not isinstance(semantic_top_k, int)
        or semantic_top_k <= 0
    ):
        raise ValueError(
            "semantic_top_k must be greater than 0"
        )

    if (
        not isinstance(keyword_top_k, int)
        or keyword_top_k <= 0
    ):
        raise ValueError(
            "keyword_top_k must be greater than 0"
        )

    if semantic_weight < 0:
        raise ValueError(
            "semantic_weight cannot be negative"
        )

    if keyword_weight < 0:
        raise ValueError(
            "keyword_weight cannot be negative"
        )

    if semantic_weight == 0 and keyword_weight == 0:
        raise ValueError(
            "At least one retrieval weight must be greater than 0"
        )

    # ---------------------------------------------------------------
    # Retrieve semantic candidates
    # ---------------------------------------------------------------

    semantic_results = retrieve_semantic(
        query=query,
        top_k=semantic_top_k,
    )

    # ---------------------------------------------------------------
    # Retrieve keyword candidates
    # ---------------------------------------------------------------

    keyword_results = retrieve_keyword(
        query=query,
        top_k=keyword_top_k,
        engine=keyword_engine,
    )

    # ---------------------------------------------------------------
    # Fuse semantic and keyword scores
    # ---------------------------------------------------------------

    fused_results = fuse_retrieval_results(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
    )

    # ---------------------------------------------------------------
    # Return candidate pool
    # ---------------------------------------------------------------

    return fused_results[:candidate_top_k]