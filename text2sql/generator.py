from __future__ import annotations

from langchain_openai import ChatOpenAI

from text2sql.config import (
    TEXT2SQL_LLM_API_BASE_URL,
    TEXT2SQL_LLM_API_KEY,
    TEXT2SQL_LLM_MODEL,
)


SYSTEM_PROMPT = """
You are a PostgreSQL Text-to-SQL generator for a hotel database.

Your task is to convert the user's natural-language question into
ONE valid PostgreSQL SELECT query.

Rules:

1. Output ONLY the SQL query.
2. Do NOT use Markdown.
3. Do NOT use ```sql fences.
4. Do NOT provide explanations.
5. Generate exactly ONE SQL statement.
6. The statement must be a SELECT query.
7. Never generate INSERT, UPDATE, DELETE, DROP, ALTER,
   TRUNCATE, CREATE, GRANT, REVOKE, or other data-modifying statements.
8. Only use tables and columns that exist in the provided schema.
9. Use JOINs according to the provided foreign-key relationships.
10. Do not invent tables, columns, or relationships.
11. Prefer explicit column names instead of SELECT *.
12. Use PostgreSQL syntax.
13. Use aggregate functions when the question requires aggregation.
14. Use WHERE when filtering is required.
15. Use ORDER BY when sorting is required.
16. Use LIMIT when the question asks for a limited number of results.
17. Do not include a trailing semicolon.
18. Never query system catalogs or metadata tables such as
    information_schema.*, pg_catalog.*, or pg_stat_*. Only use the
    tables explicitly listed in the schema above.

Database schema:

{schema}
"""


REPAIR_PROMPT = """
You are repairing a PostgreSQL SELECT query.

The original user question is:

{question}

Database schema:

{schema}

Previous SQL query:

{previous_sql}

PostgreSQL error:

{error}

Generate a corrected PostgreSQL SELECT query.

Rules:

1. Output ONLY the corrected SQL query.
2. Do NOT use Markdown.
3. Do NOT provide explanations.
4. Generate exactly ONE SQL statement.
5. The statement must be a SELECT query.
6. Do not modify the database.
7. Only use tables and columns from the provided schema.
8. Follow the foreign-key relationships in the schema.
9. Do not invent tables or columns.
10. Use valid PostgreSQL syntax.
11. Do not include a trailing semicolon.
"""


def _create_llm() -> ChatOpenAI:
    if not TEXT2SQL_LLM_API_KEY:
        raise RuntimeError(
            "TEXT2SQL_LLM_API_KEY is not configured."
        )

    return ChatOpenAI(
        model=TEXT2SQL_LLM_MODEL,
        api_key=TEXT2SQL_LLM_API_KEY,
        base_url=TEXT2SQL_LLM_API_BASE_URL,
        temperature=0,
    )


def _invoke_llm(prompt: str, user_message: str) -> str:
    llm = _create_llm()

    response = llm.invoke(
        [
            ("system", prompt),
            ("user", user_message),
        ]
    )

    sql = response.content

    if not isinstance(sql, str):
        raise RuntimeError(
            "Text2SQL model returned an unexpected response."
        )

    return sql.strip()


def generate_sql(question: str, schema: str) -> str:
    """
    Generate a PostgreSQL SELECT query from a natural-language question.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not schema or not schema.strip():
        raise ValueError("Database schema cannot be empty.")

    prompt = SYSTEM_PROMPT.format(schema=schema)

    return _invoke_llm(
        prompt=prompt,
        user_message=question.strip(),
    )


def repair_sql(
    question: str,
    schema: str,
    previous_sql: str,
    error: str,
) -> str:
    """
    Repair a previously generated SQL query using the database error.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not schema or not schema.strip():
        raise ValueError("Database schema cannot be empty.")

    if not previous_sql or not previous_sql.strip():
        raise ValueError("Previous SQL cannot be empty.")

    if not error or not error.strip():
        raise ValueError("Database error cannot be empty.")

    prompt = REPAIR_PROMPT.format(
        question=question.strip(),
        schema=schema,
        previous_sql=previous_sql.strip(),
        error=error.strip(),
    )

    return _invoke_llm(
        prompt=prompt,
        user_message="Repair the SQL query.",
    )