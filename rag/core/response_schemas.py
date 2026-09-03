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


class RAGTokenUsage(BaseModel):
    input_tokens: StrictInt
    output_tokens: StrictInt
    total_tokens: StrictInt


class RAGResponse(BaseModel):
    """
    Final application-level response returned by the RAG pipeline.
    """

    answer: str

    sources: list[RAGSource]

    token_usage: RAGTokenUsage | None = None