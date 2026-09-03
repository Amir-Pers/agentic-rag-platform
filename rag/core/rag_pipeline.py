from rag.generation.llm import get_structured_llm
from rag.generation.prompts import build_rag_prompt, build_rag_context
from rag.core.response_schemas import RAGLLMResponse, RAGResponse, RAGTokenUsage
from rag.generation.source_mapping import build_sources
from rag.retrieval.hybrid_search import retrieve_hybrid
from rag.reranker.service import get_reranker


def answer_question(
    question: str,
    top_k: int = 5,
    candidate_top_k: int = 10,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
    reranker: str = "none",
) -> RAGResponse:
    """
    Retrieve relevant context using hybrid search, optionally rerank
    the candidate pool, and generate a structured source-aware answer.

        Query
          ↓
        Hybrid Search
          ↓
        Candidate Pool
          ↓
        Reranker
          ↓
        Final Top-K
          ↓
        Context Building
          ↓
        LLM
          ↓
        Source Mapping
          ↓
        RAGResponse
    """

    # ---------------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------------

    if not question or not question.strip():
        raise ValueError(
            "Question cannot be empty"
        )

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0"
        )

    if (
        not isinstance(candidate_top_k, int)
        or candidate_top_k <= 0
    ):
        raise ValueError(
            "candidate_top_k must be greater than 0"
        )

    if (
        not isinstance(semantic_top_k, int)
        or semantic_top_k <= 0
    ):
        raise ValueError(
            "semantic_top_k must be greater than 0"
        )

    if (
        not isinstance(keyword_top_k, int)
        or keyword_top_k <= 0
    ):
        raise ValueError(
            "keyword_top_k must be greater than 0"
        )

    if candidate_top_k < top_k:
        raise ValueError(
            "candidate_top_k must be greater than or equal to top_k"
        )

    # ---------------------------------------------------------------
    # Hybrid retrieval
    # ---------------------------------------------------------------

    candidates = retrieve_hybrid(
        query=question,
        candidate_top_k=candidate_top_k,
        semantic_top_k=semantic_top_k,
        keyword_top_k=keyword_top_k,
        keyword_engine=keyword_engine,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
    )

    # ---------------------------------------------------------------
    # Reranking
    # ---------------------------------------------------------------

    reranker_service = get_reranker(
        reranker
    )

    results = reranker_service.rerank(
        query=question,
        candidates=candidates,
        top_k=top_k,
    )

    # ---------------------------------------------------------------
    # Build context
    # ---------------------------------------------------------------

    context = build_rag_context(
        results
    )

    prompt = build_rag_prompt(
        context=context,
        question=question,
    )

    # ---------------------------------------------------------------
    # LLM generation
    # ---------------------------------------------------------------

    llm = get_structured_llm(
        RAGLLMResponse,
        include_raw=False,
    )

    llm_result = llm.invoke(prompt)

    llm_response = llm_result["parsed"]
    raw_llm_response = llm_result["raw"]

    usage_metadata = getattr(
        raw_llm_response,
        "usage_metadata",
        None,
    )

    token_usage = None

    if usage_metadata:
        token_usage = RAGTokenUsage(
            input_tokens=usage_metadata["input_tokens"],
            output_tokens=usage_metadata["output_tokens"],
            total_tokens=usage_metadata["total_tokens"],
        )

    # ---------------------------------------------------------------
    # Source mapping
    # ---------------------------------------------------------------

    sources = build_sources(
        used_chunk_ids=llm_response.used_chunk_ids,
        retrieved_chunks=results,
    )

    # ---------------------------------------------------------------
    # Final response
    # ---------------------------------------------------------------

    return RAGResponse(
        answer=llm_response.answer,
        sources=sources,
        token_usage=token_usage,
    )