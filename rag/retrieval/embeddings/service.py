from rag.core.config import EMBEDDING_MODEL, EMBEDDING_PROVIDER

from rag.retrieval.embeddings.base import EmbeddingProvider
from rag.retrieval.embeddings.ollama import OllamaEmbedding


def get_embedding_provider(
    provider: str = EMBEDDING_PROVIDER,
    model: str = EMBEDDING_MODEL,
) -> EmbeddingProvider:
    """
    Return the configured embedding provider.
    """

    if provider == "ollama":
        return OllamaEmbedding(model=model)

    raise ValueError(
        f"Unsupported embedding provider: {provider}"
    )