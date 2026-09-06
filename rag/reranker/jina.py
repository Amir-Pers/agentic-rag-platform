from rag.reranker.base import BaseReranker
from rag.reranker.llama_cpp import LlamaCppClient


class JinaReranker(BaseReranker):
    """
    Jina reranker implementation using a llama.cpp server.
    """

    DEFAULT_MODEL = (
        "jina-reranker-v2-base-multilingual-Q4_K_M.gguf"
    )

    def __init__(
        self,
        client: LlamaCppClient,
        model: str = DEFAULT_MODEL,
    ):
        self.client = client
        self.model = model

    @property
    def supports_relevance_gate(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> list[dict]:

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

        if not candidates:
            return []

        documents = [
            candidate["content"]
            for candidate in candidates
        ]

        rerank_results = self.client.rerank(
            query=query,
            documents=documents,
            model=self.model,
        )

        ranked_candidates = []

        for result in rerank_results:
            index = result["index"]
            score = result["relevance_score"]

            candidate = candidates[index].copy()

            candidate["reranker_score"] = score

            ranked_candidates.append(candidate)

        ranked_candidates.sort(
            key=lambda result: (
                result["reranker_score"],
                result["id"],
            ),
            reverse=True,
        )

        return ranked_candidates[:top_k]