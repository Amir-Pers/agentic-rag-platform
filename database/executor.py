"""
SQL Query Executor

This module is responsible for executing controlled SQL queries against
PostgreSQL using the shared database connection pool.

The SQL query itself is defined elsewhere in the SQL query layer.
This module does not generate SQL and does not accept arbitrary SQL
from the Agent or LLM.

Database connection is provided by:

    database.connection.get_connection
"""

from database.connection import get_connection


def execute_query(query, params=None):
    """
    Execute a parameterized SQL query and return all result rows.

    Args:
        query: SQL query containing PostgreSQL parameter placeholders.
        params: Parameters passed to the query.

    Returns:
        A list of rows returned by PostgreSQL.
    """

    if params is None:
        params = []

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchall()