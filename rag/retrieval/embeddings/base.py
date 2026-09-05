from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """
    Provider-independent interface for text embeddings.
    """

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding for a single text.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Return the embedding dimension produced by this provider.
        """
        raise NotImplementedError