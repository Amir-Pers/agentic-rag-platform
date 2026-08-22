from pydantic import BaseModel, Field, StrictInt


class RAGLLMResponse(BaseModel):
    """
    Structured response returned by the RAG LLM.
    """

    answer: str = Field(
        description=(
            "The answer to the user's question based only "
            "on the provided context."
        )
    )

    used_chunk_ids: list[StrictInt] = Field(
        description=(
            "IDs of the retrieved chunks used to formulate "
            "the answer."
        )
    )