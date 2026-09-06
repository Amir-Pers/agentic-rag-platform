from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """
    Abstract interface for document reranking.

    A reranker receives a user query and a candidate pool
    produced by the retrieval layer, then returns the candidates
    ordered by reranker relevance.
    """

    @property
    @abstractmethod
    def supports_relevance_gate(self) -> bool:
        """
        Whether this reranker provides a score suitable for
        relevance gating.
        """
        raise NotImplementedError


    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        Rerank retrieval candidates for a query.

        Args:
            query:
                The user's search query.

            candidates:
                Candidate chunks produced by the retrieval layer.

            top_k:
                Maximum number of candidates to return.

        Returns:
            Candidates ordered by descending reranker relevance.
        """
        raise NotImplementedError