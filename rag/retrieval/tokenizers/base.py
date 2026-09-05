from abc import ABC, abstractmethod


class TokenizerProvider(ABC):
    """
    Provider-independent interface for text tokenization.
    """

    @abstractmethod
    def tokenize(self, text: str) -> list[int]:
        """
        Tokenize text and return token IDs.
        """
        raise NotImplementedError

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """
        Return the number of tokens in text.
        """
        raise NotImplementedError

    @abstractmethod
    def get_token_offsets(self, text: str) -> list[tuple[int, int]]:
        """
        Return character offsets for each token.
        """
        raise NotImplementedError