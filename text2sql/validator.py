from __future__ import annotations

import re

from text2sql.config import (
    TEXT2SQL_MAX_JOINS,
    TEXT2SQL_MAX_QUERY_LENGTH,
)


FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "GRANT",
    "REVOKE",
    "COMMENT",
    "VACUUM",
    "ANALYZE",
    "CALL",
    "DO",
    "MERGE",
    "COPY",
    "SET",
}


def _remove_sql_comments(sql: str) -> str:
    """
    Remove SQL comments before validation.
    """

    sql = re.sub(
        r"/\*.*?\*/",
        " ",
        sql,
        flags=re.DOTALL,
    )

    sql = re.sub(
        r"--[^\r\n]*",
        " ",
        sql,
    )

    return sql


def validate_sql(sql: str) -> str:
    """
    Validate a generated SQL query before database execution.

    Returns the cleaned SQL if valid.
    Raises ValueError if the query is unsafe or invalid.
    """

    if not isinstance(sql, str):
        raise ValueError("Generated SQL must be a string.")

    sql = sql.strip()

    if not sql:
        raise ValueError("Generated SQL is empty.")

    if len(sql) > TEXT2SQL_MAX_QUERY_LENGTH:
        raise ValueError(
            "Generated SQL exceeds the maximum allowed length."
        )

    sql = _remove_sql_comments(sql).strip()

    if not sql:
        raise ValueError(
            "Generated SQL is empty after removing comments."
        )

    # Only one SQL statement is allowed.
    if ";" in sql:
        raise ValueError(
            "Multiple SQL statements are not allowed."
        )

    # The query must start with SELECT.
    if not re.match(r"^\s*SELECT\b", sql, flags=re.IGNORECASE):
        raise ValueError(
            "Only SELECT queries are allowed."
        )

    # Block dangerous SQL keywords.
    for keyword in FORBIDDEN_KEYWORDS:
        pattern = rf"\b{re.escape(keyword)}\b"

        if re.search(
            pattern,
            sql,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                f"Forbidden SQL keyword detected: {keyword}"
            )

    # Limit JOIN complexity.
    join_count = len(
        re.findall(
            r"\bJOIN\b",
            sql,
            flags=re.IGNORECASE,
        )
    )

    if join_count > TEXT2SQL_MAX_JOINS:
        raise ValueError(
            f"Query contains too many JOINs. "
            f"Maximum allowed: {TEXT2SQL_MAX_JOINS}"
        )

    return sql.strip()