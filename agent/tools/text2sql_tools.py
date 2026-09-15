from __future__ import annotations

from langchain_core.tools import tool

from tools.text2sql_tool import query_database


@tool
def query_database_tool(question: str) -> str:
    """
    Query the database for analytical questions that require
    SQL, such as counts, averages, totals, comparisons, aggregations,
    filtering, sorting, or multi-table analysis.
    
    Use dedicated hotel tools instead when they can directly answer
    the user's request.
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


TEXT2SQL_TOOLS = [
    query_database_tool,
]