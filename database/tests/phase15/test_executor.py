"""
Phase 16 — SQL Executor Tests

These tests verify that the SQL query layer and the SQL executor
can successfully execute controlled queries against PostgreSQL.

The tests use the real PostgreSQL database through the shared
connection pool.

Run this test from the project root with:

    python -m unittest database.tests.phase15.test_executor -v
"""

import unittest
from datetime import date

from database.executor import execute_query
from database.queries import (
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
)


class TestSQLExecutor(unittest.TestCase):

    def test_search_hotels(self):
        query, params = search_hotels()

        rows = execute_query(query, params)

        self.assertIsInstance(rows, list)

    def test_search_rooms(self):
        query, params = search_rooms()

        rows = execute_query(query, params)

        self.assertIsInstance(rows, list)

    def test_check_room_availability(self):
        query, params = check_room_availability(
            check_in=date(2030, 1, 10),
            check_out=date(2030, 1, 12),
        )

        rows = execute_query(query, params)

        self.assertIsInstance(rows, list)

    def test_get_customer_bookings(self):
        query, params = get_customer_bookings()

        rows = execute_query(query, params)

        self.assertIsInstance(rows, list)

    def test_get_booking(self):
        query, params = get_booking(1)

        rows = execute_query(query, params)

        self.assertIsInstance(rows, list)


if __name__ == "__main__":
    unittest.main()