from __future__ import annotations

from database.connection import get_connection


ALLOWED_TABLES = {
    "hotel_hotel",
    "hotel_room",
    "hotel_customer",
    "hotel_booking",
}


def _get_columns(connection):
    query = """
        SELECT
            table_name,
            column_name,
            data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = ANY(%s)
        ORDER BY table_name, ordinal_position;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, [list(ALLOWED_TABLES)])
        return cursor.fetchall()


def _get_foreign_keys(connection):
    query = """
        SELECT
            tc.table_name,
            kcu.column_name,
            ccu.table_name AS foreign_table_name,
            ccu.column_name AS foreign_column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
            ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage AS ccu
            ON ccu.constraint_name = tc.constraint_name
            AND ccu.table_schema = tc.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema = 'public'
          AND tc.table_name = ANY(%s)
        ORDER BY tc.table_name, kcu.column_name;
    """

    with connection.cursor() as cursor:
        cursor.execute(query, [list(ALLOWED_TABLES)])
        return cursor.fetchall()


def get_database_schema() -> str:
    """
    Return the schema of the allowed hotel database tables,
    including columns and foreign-key relationships.
    """

    with get_connection() as connection:
        columns = _get_columns(connection)
        foreign_keys = _get_foreign_keys(connection)

    if not columns:
        raise RuntimeError(
            "No allowed hotel database tables were found."
        )

    tables: dict[str, list[tuple[str, str]]] = {}

    for table_name, column_name, data_type in columns:
        tables.setdefault(table_name, []).append(
            (column_name, data_type)
        )

    lines: list[str] = []

    for table_name in sorted(tables):
        lines.append(f"TABLE {table_name}")

        for column_name, data_type in tables[table_name]:
            lines.append(
                f"  - {column_name}: {data_type}"
            )

        lines.append("")

    if foreign_keys:
        lines.append("RELATIONSHIPS")

        for (
            table_name,
            column_name,
            foreign_table_name,
            foreign_column_name,
        ) in foreign_keys:
            lines.append(
                f"  - "
                f"{table_name}.{column_name} "
                f"-> "
                f"{foreign_table_name}.{foreign_column_name}"
            )

    return "\n".join(lines).strip()