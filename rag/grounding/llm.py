from rag.core.config import GROUNDING_MODEL, GROUNDING_PROVIDER
from rag.grounding.prompts import GROUNDING_PROMPT_TEMPLATE
from rag.core.response_schemas import RAGGroundingResult
from rag.generation.llm.service import get_llm_provider
from rag.grounding.base import GroundingProvider



class LLMGroundingProvider(GroundingProvider):
    """
    Grounding provider that uses an LLM to validate
    whether a generated answer is supported by its context.
    """

    def __init__(
        self,
        provider: str = GROUNDING_PROVIDER,
        model: str = GROUNDING_MODEL,
    ) -> None:
        self._llm_provider = get_llm_provider(
            provider=provider,
            model=model,
        )

        self._llm = self._llm_provider.get_structured_llm(
            RAGGroundingResult,
        )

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

        return self._llm.invoke(prompt)