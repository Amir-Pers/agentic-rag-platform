from rag.core.rag_pipeline import answer_question
from rag.core.response_schemas import RAGResponse


def search_hotel_knowledge(
    question: str,
    top_k: int = 5,
    candidate_top_k: int = 10,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
    reranker: str = "bge",
) -> RAGResponse:
    """
    Search hotel knowledge using the validated RAG pipeline.

    The tool retrieves relevant hotel documents and returns
    a grounded answer together with source information.
    """
    return answer_question(
        question=question,
        top_k=top_k,
        candidate_top_k=candidate_top_k,
        semantic_top_k=semantic_top_k,
        keyword_top_k=keyword_top_k,
        keyword_engine=keyword_engine,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
        reranker=reranker,
    )