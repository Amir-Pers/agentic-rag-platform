import requests

from rag.reranker.base import BaseReranker
from rag.core.config import (
    RERANKER_API_BASE_URL,
    RERANKER_API_KEY,
)


class OpenAICompatibleRerankerClient:
    """
    HTTP client for OpenAI-compatible reranking APIs.
    """

    def __init__(
        self,
        base_url: str = RERANKER_API_BASE_URL,
        api_key: str = RERANKER_API_KEY,
        timeout: float = 120.0,
    ) -> None:
        if not base_url or not base_url.strip():
            raise ValueError(
                "Reranker API base URL is not configured."
            )

        if not api_key or not api_key.strip():
            raise ValueError(
                "Reranker API key is not configured."
            )

        if timeout <= 0:
            raise ValueError(
                "timeout must be greater than 0"
            )

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: list[str],
        model: str,
        top_n: int,
    ) -> list[dict]:
        """
        Rerank documents using an OpenAI-compatible
        reranking API.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if not isinstance(documents, list):
            raise TypeError(
                "documents must be a list"
            )

        if not documents:
            return []

        if any(
            not isinstance(document, str)
            for document in documents
        ):
            raise TypeError(
                "All documents must be strings"
            )

        if not model or not model.strip():
            raise ValueError(
                "model cannot be empty"
            )

        if not isinstance(top_n, int) or top_n <= 0:
            raise ValueError(
                "top_n must be greater than 0"
            )

        response = requests.post(
            url=f"{self.base_url}/rerank",
            headers={
                "Authorization": (
                    f"Bearer {self.api_key}"
                ),
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "query": query,
                "documents": [
                    {"text": document}
                    for document in documents
                ],
                "top_n": top_n,
            },
            timeout=self.timeout,
        )

        if not response.ok:
            raise RuntimeError(
                "Reranker API returned HTTP "
                f"{response.status_code}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Invalid JSON response from reranker API"
            ) from exc

        results = data.get("results")

        if not isinstance(results, list):
            raise RuntimeError(
                "Invalid reranking response: "
                "'results' is missing or invalid"
            )

        return results


class OpenAICompatibleReranker(BaseReranker):
    """
    Reranker implementation using an OpenAI-compatible
    reranking API.
    """

    def __init__(
        self,
        client: OpenAICompatibleRerankerClient,
        model: str,
    ) -> None:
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
            top_n=top_k,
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