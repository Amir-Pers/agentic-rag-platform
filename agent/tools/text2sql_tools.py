from __future__ import annotations

from langchain_core.tools import tool

from tools.text2sql_tool import query_database


@tool
def query_database_tool(question: str) -> str:
    """
    Query the database for analytical questions that require
    SQL, such as counts, averages, totals, comparisons, aggregations,
    filtering, sorting, or multi-table analysis.
    """

    return query_database(question)


TEXT2SQL_TOOLS = [
    query_database_tool,
]