from typing import TypeVar

from langchain_openai import ChatOpenAI

from rag.core.config import (
    GROUNDING_API_BASE_URL,
    GROUNDING_API_KEY,
)
from rag.core.response_schemas import RAGGroundingResult
from rag.grounding.base import GroundingProvider
from rag.grounding.prompts import GROUNDING_PROMPT_TEMPLATE


SchemaT = TypeVar("SchemaT")


class OpenAICompatibleGrounding(GroundingProvider):
    """
    Grounding provider for OpenAI-compatible APIs.

    This implementation can be used with providers such as
    OpenRouter and other APIs exposing an OpenAI-compatible
    chat completions interface.
    """

    def __init__(
        self,
        model: str,
        base_url: str = GROUNDING_API_BASE_URL,
        api_key: str = GROUNDING_API_KEY,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

        self._llm: ChatOpenAI | None = None
        self._structured_llm_cache: dict[type, object] = {}

    def get_llm(self) -> ChatOpenAI:
        """
        Return the shared ChatOpenAI instance.

        The instance is created lazily and reused.
        """

        if self._llm is None:
            if not self.base_url:
                raise ValueError(
                    "Grounding API base URL is not configured."
                )

            if not self.api_key:
                raise ValueError(
                    "Grounding API key is not configured."
                )

            self._llm = ChatOpenAI(
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
            )

        return self._llm

    def get_structured_llm(
        self,
        schema: type[SchemaT],
    ):
        """
        Return a cached structured-output LLM for the given schema.
        """

        if schema not in self._structured_llm_cache:
            self._structured_llm_cache[schema] = (
                self.get_llm().with_structured_output(schema)
            )

        return self._structured_llm_cache[schema]

    def validate(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> RAGGroundingResult:
        """
        Validate whether the generated answer is grounded
        in the provided context.
        """

        if not question or not question.strip():
            raise ValueError(
                "Question must not be empty."
            )

        if not context or not context.strip():
            raise ValueError(
                "Context must not be empty."
            )

        if not answer or not answer.strip():
            raise ValueError(
                "Answer must not be empty."
            )

        prompt = GROUNDING_PROMPT_TEMPLATE.format(
            question=question,
            context=context,
            answer=answer,
        )

        llm = self.get_structured_llm(
            RAGGroundingResult,
        )

        return llm.invoke(prompt)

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