from rag.grounding.base import GroundingProvider
from rag.grounding.llm import LLMGroundingProvider


def get_grounding_provider() -> GroundingProvider:
    """
    Return the configured grounding provider.
    """

    return LLMGroundingProvider()