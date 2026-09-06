import math
import re
from collections import Counter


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


class BM25Index:
    """
    In-memory BM25 index built from a document corpus.

    Corpus-level statistics are calculated once during initialization
    and reused across multiple search queries.
    """

    def __init__(
        self,
        documents: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b

        self._tokenized_documents = [
            _tokenize(document["content"])
            for document in documents
        ]

        self._document_count = len(
            self._tokenized_documents
        )

        self._document_lengths = [
            len(tokens)
            for tokens in self._tokenized_documents
        ]

        self._average_document_length = (
            sum(self._document_lengths)
            / self._document_count
            if self._document_count
            else 0.0
        )

        self._document_frequency = Counter()

        self._term_frequencies = []

        for tokens in self._tokenized_documents:
            term_frequency = Counter(tokens)
            self._term_frequencies.append(term_frequency)

            for token in term_frequency:
                self._document_frequency[token] += 1

        self._idf = {
            token: math.log(
                1
                + (
                    self._document_count - document_frequency + 0.5
                )
                / (
                    document_frequency + 0.5
                )
            )
            for token, document_frequency
            in self._document_frequency.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Search the indexed corpus using BM25.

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

        if not self.documents:
            return []

        query_tokens = _tokenize(query)

        if not query_tokens:
            return []

        scored_documents = []

        for (
            document,
            term_frequency,
            document_length,
        ) in zip(
            self.documents,
            self._term_frequencies,
            self._document_lengths,
        ):
            score = 0.0

            for token in query_tokens:
                idf = self._idf.get(token)

                if idf is None:
                    continue

                tf = term_frequency.get(token, 0)

                if tf == 0:
                    continue

                normalization = (
                    1
                    - self.b
                    + self.b
                    * (
                        document_length
                        / self._average_document_length
                    )
                )

                score += idf * (
                    (
                        tf * (self.k1 + 1)
                    )
                    / (
                        tf
                        + self.k1 * normalization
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

        return scored_documents[:top_k]



def _bm25_scores(
    query: str,
    documents: list[dict],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    """
    Calculate BM25 scores for a query against a chunk corpus.

    This function is kept as the direct BM25 calculation entry point
    for compatibility and testing. The optimized retrieval path uses
    BM25Index.
    """

    index = BM25Index(
        documents=documents,
        k1=k1,
        b=b,
    )

    return index.search(
        query=query,
        top_k=len(documents),
    )


def retrieve_bm25(
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve document chunks using BM25 keyword relevance.
    The corpus is loaded and indexed before the search.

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
    from rag.retrieval.bm25_manager import get_bm25_index_manager

    index = get_bm25_index_manager().get_index()

    return index.search(
        query=query,
        top_k=top_k,
    )