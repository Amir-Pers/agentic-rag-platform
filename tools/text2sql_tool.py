from __future__ import annotations

from text2sql.pipeline import run_text2sql


def query_database(question: str) -> str:
    """
    Query the database using natural language.

    The question is converted to a PostgreSQL SELECT query,
    validated, executed, and the database result is returned.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    return run_text2sql(question.strip())