from rag.reranker.base import BaseReranker


class NoOpReranker(BaseReranker):
    """
    Reranker implementation that does not perform reranking.

    Candidates are returned in their existing order.
    """

    @property
    def supports_relevance_gate(self) -> bool:
        return False

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        Return candidates without changing their ranking.

        Args:
            query:
                The user's search query.

            candidates:
                Candidate chunks produced by retrieval.

            top_k:
                Maximum number of candidates to return.

        Returns:
            The first ``top_k`` candidates in their original order.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                "top_k must be greater than 0"
            )

        if not isinstance(candidates, list):
            raise TypeError(
                "candidates must be a list"
            )

        return [
            candidate.copy()
            for candidate in candidates[:top_k]
        ]