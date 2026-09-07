from rag.core.config import (
    GROUNDING_MODEL,
    GROUNDING_PROVIDER,
)

from rag.grounding.base import GroundingProvider
from rag.grounding.llm import LLMGroundingProvider
from rag.grounding.openai_compatible import OpenAICompatibleGrounding


def get_grounding_provider() -> GroundingProvider:
    """
    Return the configured grounding provider.
    """

    if GROUNDING_PROVIDER == "ollama":
        return LLMGroundingProvider(
            provider="ollama",
            model=GROUNDING_MODEL,
        )

    if GROUNDING_PROVIDER == "api":
        return OpenAICompatibleGrounding(
            model=GROUNDING_MODEL,
        )

    raise ValueError(
        f"Unsupported grounding provider: {GROUNDING_PROVIDER}"
    )