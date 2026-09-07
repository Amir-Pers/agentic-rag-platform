from abc import ABC, abstractmethod

from rag.core.response_schemas import RAGGroundingResult


class GroundingProvider(ABC):
    """
    Abstract interface for validating whether a generated answer
    is grounded in the provided context.
    """

    @abstractmethod
    def validate(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> RAGGroundingResult:
        raise NotImplementedError