from typing import Any
import requests

from rag.core.config import (
    EMBEDDING_API_BASE_URL,
    EMBEDDING_API_KEY,
    EMBEDDING_DIMENSION,
)
from rag.retrieval.embeddings.base import EmbeddingProvider


class OpenAICompatibleEmbedding(EmbeddingProvider):
    """
    Embedding provider for OpenAI-compatible APIs.
    """

    def __init__(
        self,
        model: str,
        base_url: str = EMBEDDING_API_BASE_URL,
        api_key: str = EMBEDDING_API_KEY,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding using an OpenAI-compatible API.
        """

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        if not self.base_url:
            raise ValueError(
                "Embedding API base URL is not configured."
            )

        if not self.api_key:
            raise ValueError(
                "Embedding API key is not configured."
            )

        response = requests.post(
            f"{self.base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "input": text,
            },
            timeout=60,
        )

        response.raise_for_status()

        data: dict[str, Any] = response.json()
        embedding = data["data"][0]["embedding"]

        actual_dimension = len(embedding)

        if actual_dimension != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch for model '{self.model}': "
                f"configured={self.dimension}, actual={actual_dimension}"
            )

        return embedding