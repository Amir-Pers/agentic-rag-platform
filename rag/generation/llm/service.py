from rag.core.config import LLM_MODEL, LLM_PROVIDER

from rag.generation.llm.base import LLMProvider
from rag.generation.llm.ollama import OllamaLLM
from rag.generation.llm.openai_compatible import OpenAICompatibleLLM


def get_llm_provider(
    provider: str = LLM_PROVIDER,
    model: str = LLM_MODEL,
) -> LLMProvider:
    """
    Return the configured LLM provider.
    """

    if provider == "ollama":
        return OllamaLLM(model=model)

    if provider == "api":
        return OpenAICompatibleLLM(model=model)

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )