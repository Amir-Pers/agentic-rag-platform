from rag.llm import get_structured_llm
from rag.prompts import build_rag_prompt, build_rag_context
from rag.retrieval import retrieve
from rag.response_schemas import RAGLLMResponse, RAGResponse
from rag.source_mapping import build_sources


def answer_question(question: str, top_k: int = 5) -> RAGResponse:
    """
    Retrieve relevant context and generate a structured source-aware
    answer with Qwen3-8B.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    results = retrieve(
        query=question,
        top_k=top_k,
    )

    context = build_rag_context(results)

    prompt = build_rag_prompt(
        context=context,
        question=question,
    )

    llm = get_structured_llm(RAGLLMResponse)

    llm_response = llm.invoke(prompt)

    sources = build_sources(
        used_chunk_ids=llm_response.used_chunk_ids,
        retrieved_chunks=results,
    )

    return RAGResponse(
        answer=llm_response.answer,
        sources=sources,
    )