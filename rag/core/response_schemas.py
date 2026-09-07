from pydantic import BaseModel, Field, StrictInt


class RAGLLMResponse(BaseModel):
    """
    Structured response returned directly by the RAG LLM.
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


class RAGGroundingResult(BaseModel):
    """
    Structured result returned by the grounding validator.
    """

    grounded: bool = Field(
        description=(
            "Whether the generated answer is fully supported "
            "by the provided context."
        )
    )


class RAGSource(BaseModel):
    """
    Source metadata associated with a retrieved RAG chunk.
    """

    chunk_id: StrictInt
    document_id: StrictInt
    chunk_index: StrictInt

    source: str
    page: StrictInt
    section: str | None
    content: str



class RAGResponse(BaseModel):
    """
    Final application-level response returned by the RAG pipeline.
    """

    answer: str

    sources: list[RAGSource]
