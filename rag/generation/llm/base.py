from abc import ABC, abstractmethod
from typing import Any, TypeVar


SchemaT = TypeVar("SchemaT")


class LLMProvider(ABC):
    """
    Provider-independent interface for language models.
    """

    @abstractmethod
    def get_llm(self) -> Any:
        """
        Return the underlying language model.
        """
        raise NotImplementedError

    @abstractmethod
    def get_structured_llm(self, schema: type[SchemaT]) -> Any:
        """
        Return a structured-output LLM for the given schema.
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """
        Close provider resources.
        """
        raise NotImplementedError

    @abstractmethod
    async def aclose(self) -> None:
        """
        Close provider resources asynchronously.
        """
        raise NotImplementedError