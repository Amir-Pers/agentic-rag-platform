import ollama

from rag.core.config import EMBEDDING_DIMENSION
from rag.retrieval.embeddings.base import EmbeddingProvider


class OllamaEmbedding(EmbeddingProvider):
    """
    Embedding provider using Ollama.
    """

    def __init__(self, model: str = "bge-m3") -> None:
        self.model = model

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding using Ollama.
        """

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        response = ollama.embed(
            model=self.model,
            input=text,
        )

        embedding = response["embeddings"][0]

        actual_dimension = len(embedding)

        if actual_dimension != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch for model '{self.model}': "
                f"configured={self.dimension}, actual={actual_dimension}"
            )

        return embedding