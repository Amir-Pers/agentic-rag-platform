from typing import TypeVar

from langchain_ollama import ChatOllama

from rag.generation.llm.base import LLMProvider


SchemaT = TypeVar("SchemaT")


class OllamaLLM(LLMProvider):
    """
    LLM provider using Ollama.
    """

    def __init__(self, model: str = "qwen3:8b") -> None:
        self.model = model
        self._llm: ChatOllama | None = None
        self._structured_llm_cache: dict[type, object] = {}

    def get_llm(self) -> ChatOllama:
        """
        Return the shared ChatOllama instance.

        The instance is created lazily and reused.
        """

        if self._llm is None:
            self._llm = ChatOllama(model=self.model)

        return self._llm

    def get_structured_llm(self, schema: type[SchemaT]):
        """
        Return a cached structured-output LLM for the given schema.
        """

        if schema not in self._structured_llm_cache:
            self._structured_llm_cache[schema] = (
                self.get_llm().with_structured_output(schema)
            )

        return self._structured_llm_cache[schema]

    def close(self) -> None:
        """
        Close the synchronous HTTP client.
        """

        if self._llm is None:
            self._structured_llm_cache.clear()
            return

        client = getattr(self._llm, "_client", None)

        if client is not None:
            client.close()

        self._structured_llm_cache.clear()
        self._llm = None

    async def aclose(self) -> None:
        """
        Close synchronous and asynchronous HTTP clients.
        """

        if self._llm is None:
            self._structured_llm_cache.clear()
            return

        client = getattr(self._llm, "_client", None)
        async_client = getattr(self._llm, "_async_client", None)

        if client is not None:
            client.close()

        if async_client is not None:
            await async_client.close()

        self._structured_llm_cache.clear()
        self._llm = None