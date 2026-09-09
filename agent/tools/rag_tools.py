from __future__ import annotations

from langchain_core.tools import tool

from tools.rag_tool import search_hotel_knowledge


@tool
def search_hotel_knowledge_tool(
    question: str,
    top_k: int = 5,
    candidate_top_k: int = 10,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
    reranker: str = "none",
) -> str:
    """Search the hotel's knowledge base for factual information.

    Use this tool when the user asks about hotel policies,
    cancellation rules, services, facilities, rules, or other
    information that may be stored in the hotel knowledge base.

    Do not use this tool for hotel database searches such as
    hotel listings, room prices, customer bookings, or room availability.
    """
    result = search_hotel_knowledge(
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

    return result.answer


RAG_TOOLS = [
    search_hotel_knowledge_tool,
]