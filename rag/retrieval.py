import math
import re
from collections import Counter

from rag.embedding import embed_text
from rag.vector_store import (
    get_all_chunks,
    search_similar_documents,
)


def retrieve(query: str, top_k: int = 5) -> list[dict]:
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



def _tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25 retrieval.

    This tokenizer is intentionally simple and deterministic
    for the current MVP corpus.
    """

    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE,
    )


def _bm25_scores(
    query: str,
    documents: list[dict],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    """
    Calculate BM25 scores for a query against a chunk corpus.
    """

    if not documents:
        return []

    query_tokens = _tokenize(query)

    if not query_tokens:
        return []

    tokenized_documents = [
        _tokenize(document["content"])
        for document in documents
    ]

    document_count = len(tokenized_documents)

    document_lengths = [
        len(tokens)
        for tokens in tokenized_documents
    ]

    average_document_length = (
        sum(document_lengths) / document_count
    )

    document_frequency = Counter()

    for tokens in tokenized_documents:
        for token in set(tokens):
            document_frequency[token] += 1

    scored_documents = []

    for document, tokens, document_length in zip(
        documents,
        tokenized_documents,
        document_lengths,
    ):
        term_frequency = Counter(tokens)

        score = 0.0

        for token in query_tokens:
            df = document_frequency.get(token, 0)

            if df == 0:
                continue

            tf = term_frequency.get(token, 0)

            if tf == 0:
                continue

            idf = math.log(
                1
                + (
                    document_count - df + 0.5
                )
                / (
                    df + 0.5
                )
            )

            normalization = (
                1
                - b
                + b
                * (
                    document_length
                    / average_document_length
                )
            )

            score += idf * (
                (
                    tf * (k1 + 1)
                )
                / (
                    tf
                    + k1 * normalization
                )
            )

        if score > 0:
            result = document.copy()
            result["score"] = score
            scored_documents.append(result)

    scored_documents.sort(
        key=lambda item: (
            -item["score"],
            item["document_id"],
            item["chunk_index"],
        )
    )

    return scored_documents


def retrieve_bm25(
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve document chunks using BM25 keyword relevance.

    Args:
        query: The user's search query.
        top_k: Maximum number of chunks to return.

    Returns:
        A list of chunks ordered by descending BM25 score.

    Raises:
        ValueError: If the query is empty or top_k is invalid.
    """

    if not query.strip():
        raise ValueError(
            "Query cannot be empty"
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0"
        )

    chunks = get_all_chunks()

    return _bm25_scores(
        query=query,
        documents=chunks,
    )[:top_k]