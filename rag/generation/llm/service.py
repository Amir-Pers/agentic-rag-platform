from rag.generation.llm.base import LLMProvider
from rag.generation.llm.ollama import OllamaLLM


def get_llm_provider(
    provider: str = "ollama",
    model: str = "qwen3:8b",
) -> LLMProvider:
    """
    Return the configured LLM provider.
    """

    if provider == "ollama":
        return OllamaLLM(model=model)

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )