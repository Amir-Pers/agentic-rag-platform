from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from text2sql.config import (
    TEXT2SQL_MAX_JOINS,
    TEXT2SQL_MAX_QUERY_LENGTH,
)
from text2sql.schema import ALLOWED_TABLES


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


def _extract_referenced_tables(sql: str) -> set[str]:
    """
    Parse SQL and return referenced physical table names.

    CTE names are excluded because they are query-local aliases,
    not real database tables.
    """

    try:
        parsed = sqlglot.parse_one(
            sql,
            read="postgres",
        )
    except Exception as exc:
        raise ValueError(
            f"Generated SQL could not be parsed: {exc}"
        ) from exc

    cte_names = {
        cte.alias_or_name.lower()
        for cte in parsed.find_all(exp.CTE)
    }

    tables: set[str] = set()

    for table in parsed.find_all(exp.Table):
        table_name = table.name.lower()

        if table_name in cte_names:
            continue

        schema_name = (table.db or "").lower()

        if schema_name and schema_name != "public":
            tables.add(f"{schema_name}.{table_name}")
        else:
            tables.add(table_name)

    return tables


def _validate_referenced_tables(sql: str) -> None:
    referenced_tables = _extract_referenced_tables(sql)

    allowed_tables = {
        table.lower()
        for table in ALLOWED_TABLES
    }

    normalized_tables = set()

    for table in referenced_tables:
        if "." in table:
            schema_name, table_name = table.split(".", 1)

            if schema_name != "public":
                normalized_tables.add(table)
            else:
                normalized_tables.add(table_name)
        else:
            normalized_tables.add(table)

    disallowed = normalized_tables - allowed_tables

    if disallowed:
        raise ValueError(
            "Query references tables outside the allowed set: "
            + ", ".join(sorted(disallowed))
        )


def validate_sql(sql: str) -> str:
    """
    Validate a generated SQL query before database execution.

    Returns the cleaned SQL if valid.
    Raises ValueError if the query is unsafe or invalid.
    """

    if not isinstance(sql, str):
        raise ValueError(
            "Generated SQL must be a string."
        )

    sql = sql.strip()

    if not sql:
        raise ValueError(
            "Generated SQL is empty."
        )

    if len(sql) > TEXT2SQL_MAX_QUERY_LENGTH:
        raise ValueError(
            "Generated SQL exceeds the maximum allowed length."
        )

    sql = _remove_sql_comments(sql).strip()

    if not sql:
        raise ValueError(
            "Generated SQL is empty after removing comments."
        )

    if ";" in sql:
        raise ValueError(
            "Multiple SQL statements are not allowed."
        )

    if not re.match(
        r"^\s*SELECT\b",
        sql,
        flags=re.IGNORECASE,
    ):
        raise ValueError(
            "Only SELECT queries are allowed."
        )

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

    _validate_referenced_tables(sql)

    return sql.strip()