from rag.core.config import (
    GROUNDING_ENABLED,
    LLM_MODEL,
    LLM_PROVIDER,
)

from rag.generation.llm.service import get_llm_provider
from rag.generation.prompts import build_rag_prompt,build_rag_context
from rag.core.response_schemas import RAGLLMResponse, RAGResponse
from rag.generation.source_mapping import build_sources
from rag.retrieval.hybrid_search import retrieve_hybrid
from rag.reranker.service import get_reranker
from rag.grounding.service import get_grounding_provider
from rag.grounding.utils import strip_refusal_sentences


NOT_FOUND_MESSAGE = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."
)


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
        Answer Post-Processing
          ↓
        Grounding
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
    # Relevance gate
    # ---------------------------------------------------------------

    if reranker_service.supports_relevance_gate:
        if results and all(
            result["reranker_score"] < 0
            for result in results
        ):
            return RAGResponse(
                answer=NOT_FOUND_MESSAGE,
                sources=[],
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

    llm_provider = get_llm_provider(
        provider=LLM_PROVIDER,
        model=LLM_MODEL,
    )

    llm = llm_provider.get_structured_llm(
        RAGLLMResponse,
    )

    llm_response = llm.invoke(prompt)

    # ---------------------------------------------------------------
    # Answer grounding
    # ---------------------------------------------------------------

    if GROUNDING_ENABLED:
        clean_answer = strip_refusal_sentences(llm_response.answer)

        if clean_answer:
            grounding_provider = get_grounding_provider()

            grounding_result = grounding_provider.validate(
                question=question,
                context=context,
                answer=clean_answer,
            )

            if not grounding_result.grounded:
                return RAGResponse(
                    answer=NOT_FOUND_MESSAGE,
                    sources=[],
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
    )