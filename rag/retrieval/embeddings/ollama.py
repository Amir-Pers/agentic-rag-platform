import ollama

from rag.retrieval.embeddings.base import EmbeddingProvider


class OllamaEmbedding(EmbeddingProvider):
    """
    Embedding provider using Ollama.
    """

    def __init__(self, model: str = "bge-m3") -> None:
        self.model = model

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

        return response["embeddings"][0]