from rag.retrieval.embeddings.base import EmbeddingProvider
from rag.retrieval.embeddings.ollama import OllamaEmbedding


def get_embedding_provider(
    provider: str = "ollama",
    model: str = "bge-m3",
) -> EmbeddingProvider:
    """
    Return the configured embedding provider.
    """

    if provider == "ollama":
        return OllamaEmbedding(model=model)

    raise ValueError(
        f"Unsupported embedding provider: {provider}"
    )