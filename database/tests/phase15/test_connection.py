"""
Phase 15 — PostgreSQL Connection Test

This test verifies that the shared PostgreSQL connection pool can
successfully establish a connection and execute a simple SQL query.

The test is intentionally independent of Django and Django ORM.
It uses the connection provided by:

    database.connection.get_connection

Before running the test, make sure that:
    1. PostgreSQL is running.
    2. The required POSTGRES_* environment variables are available.
    3. The virtual environment is activated.
    4. The required dependencies are installed.

Run this test from the project root with:

    python -m unittest database.tests.phase15.test_connection -v

You can also run all tests inside the Phase 15 directory with:

    python -m unittest discover -s database/tests/phase15 -v

Expected result:

    OK
"""

import unittest

from database.connection import get_connection


class TestPostgreSQLConnection(unittest.TestCase):
    """Tests for the shared PostgreSQL connection pool."""

    def test_postgresql_connection(self):
        """Verify that PostgreSQL is reachable and accepts a simple query."""

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1;")
                result = cursor.fetchone()

        self.assertEqual(result, (1,))


if __name__ == "__main__":
    unittest.main()
