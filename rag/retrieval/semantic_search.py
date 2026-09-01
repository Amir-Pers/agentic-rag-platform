from rag.retrieval.embedding import embed_text
from rag.storage.vector_store import search_similar_documents


def retrieve_semantic(query: str, top_k: int = 5) -> list[dict]:
    """
    Retrieve the most semantically similar document chunks for a query.

    Args:
        query: The user's search query.
        top_k: Number of results to retrieve.

    Returns:
        A list of semantically similar document chunks.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    query_embedding = embed_text(query)

    return search_similar_documents(
        query_embedding,
        top_k=top_k,
    )