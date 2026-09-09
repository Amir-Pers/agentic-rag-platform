"""
Run with:
    python -m unittest agent.tests.phase18.test_sql_tools -v
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from agent.tools.sql_tools import (
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
)


class SQLToolsTests(unittest.TestCase):

    @patch("agent.tools.sql_tools._search_hotels")
    def test_search_hotels(self, mock_search):
        mock_search.return_value = []

        result = search_hotels.invoke(
            {
                "city": "تهران",
                "star_rating": 5,
            }
        )

        self.assertEqual(result, [])

        mock_search.assert_called_once_with(
            name=None,
            city="تهران",
            star_rating=5,
        )

    @patch("agent.tools.sql_tools._search_rooms")
    def test_search_rooms(self, mock_search):
        mock_search.return_value = []

        result = search_rooms.invoke(
            {
                "city": "تهران",
                "min_capacity": 2,
                "max_price": 5000000,
            }
        )

        self.assertEqual(result, [])

        mock_search.assert_called_once_with(
            hotel_name=None,
            city="تهران",
            min_capacity=2,
            max_price=5000000,
        )

    @patch("agent.tools.sql_tools._check_room_availability")
    def test_check_room_availability(self, mock_check):
        mock_check.return_value = []

        result = check_room_availability.invoke(
            {
                "check_in": "2026-09-20",
                "check_out": "2026-09-23",
                "city": "تهران",
                "min_capacity": 2,
            }
        )

        self.assertEqual(result, [])

        mock_check.assert_called_once_with(
            check_in="2026-09-20",
            check_out="2026-09-23",
            hotel_name=None,
            city="تهران",
            min_capacity=2,
        )

    @patch("agent.tools.sql_tools._get_customer_bookings")
    def test_get_customer_bookings(self, mock_get):
        mock_get.return_value = []

        result = get_customer_bookings.invoke(
            {
                "first_name": "علی",
                "last_name": "رضایی",
            }
        )

        self.assertEqual(result, [])

        mock_get.assert_called_once_with(
            first_name="علی",
            last_name="رضایی",
        )

    @patch("agent.tools.sql_tools._get_booking")
    def test_get_booking(self, mock_get):
        mock_get.return_value = None

        result = get_booking.invoke(
            {
                "booking_id": 10,
            }
        )

        self.assertIsNone(result)

        mock_get.assert_called_once_with(
            booking_id=10,
        )

    def test_tool_names(self):
        self.assertEqual(search_hotels.name, "search_hotels")
        self.assertEqual(search_rooms.name, "search_rooms")
        self.assertEqual(
            check_room_availability.name,
            "check_room_availability",
        )
        self.assertEqual(
            get_customer_bookings.name,
            "get_customer_bookings",
        )
        self.assertEqual(get_booking.name, "get_booking")


if __name__ == "__main__":
    unittest.main()