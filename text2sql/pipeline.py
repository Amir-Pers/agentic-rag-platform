from __future__ import annotations

from database.executor import execute_query
from text2sql.config import TEXT2SQL_MAX_REPAIR_ATTEMPTS
from text2sql.generator import generate_sql, repair_sql
from text2sql.schema import get_database_schema
from text2sql.validator import validate_sql


def _format_result(rows) -> str:
    """
    Convert database rows into a compact text representation.
    """

    if not rows:
        return "No results found."

    lines = []

    for row in rows:
        lines.append(
            " | ".join(str(value) for value in row)
        )

    return "\n".join(lines)


def run_text2sql(question: str) -> str:
    """
    Execute the complete Text-to-SQL pipeline.

    Flow:

        Question
        -> Schema
        -> Generate SQL
        -> Validate SQL
        -> Execute SQL
        -> Optional Repair
        -> Result
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    schema = get_database_schema()

    sql = generate_sql(
        question=question,
        schema=schema,
    )

    sql = validate_sql(sql)

    repair_attempts = 0

    while True:
        try:
            rows = execute_query(sql)

            return _format_result(rows)

        except Exception as exc:

            if repair_attempts >= TEXT2SQL_MAX_REPAIR_ATTEMPTS:
                raise RuntimeError(
                    "Database query failed after "
                    f"{repair_attempts} repair attempt(s): {exc}"
                ) from exc

            repair_attempts += 1

            sql = repair_sql(
                question=question,
                schema=schema,
                previous_sql=sql,
                error=str(exc),
            )

            sql = validate_sql(sql)