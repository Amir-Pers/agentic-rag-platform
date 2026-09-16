from __future__ import annotations

from langchain_core.tools import tool

from tools.rag_tool import search_hotel_knowledge
from tools.text2sql_tool import query_database


def _format_rag_error() -> str:
    return (
        "خطا در جست‌وجوی پایگاه دانش: "
        "در حال حاضر امکان دریافت این اطلاعات وجود ندارد."
    )


@tool
def search_knowledge_base_tool(
    question: str,
    top_k: int = 5,
    candidate_top_k: int = 10,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
    reranker: str = "bge",
) -> str:
    """Search a document knowledge base for factual information.

    Use this tool for questions that require looking up policies,
    rules, descriptions, or other unstructured document-based
    information not already known from this conversation.
    """
    try:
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

    except ValueError as exc:
        return f"ورودی نامعتبر برای جست‌وجوی پایگاه دانش: {exc}"

    except Exception:
        return _format_rag_error()


@tool
def query_database_tool(question: str) -> str:
    """Answer structured, factual, or analytical questions by
    generating and running a read-only SQL query against a database.

    Use this tool for questions that need counts, listings,
    aggregates, rankings, or any record lookup not already known
    from this conversation.

    This tool only generates and runs a read-only SQL query; it
    cannot modify the database.
    """
    try:
        return query_database(question)

    except ValueError as exc:
        return (
            "این پرسش قابل پاسخ‌گویی از طریق داده‌های مجاز نیست: "
            f"{exc}"
        )

    except RuntimeError as exc:
        return (
            "خطا در اجرای پرس‌وجو: در حال حاضر امکان دریافت "
            "این اطلاعات وجود ندارد."
        )

    except Exception:
        return "خطای غیرمنتظره در پردازش درخواست پایگاه داده."


GENERIC_TOOLS = [
    search_knowledge_base_tool,
    query_database_tool,
]