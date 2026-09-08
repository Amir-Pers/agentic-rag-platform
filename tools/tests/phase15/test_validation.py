"""
Run with:
    python -m unittest tools.tests.phase15.test_validation -v
"""

import unittest
from datetime import date

from pydantic import ValidationError

from tools.validation import (
    SearchHotelsInput,
    SearchRoomsInput,
    CheckRoomAvailabilityInput,
    GetCustomerBookingsInput,
    GetBookingInput,
)


class TestSearchHotelsInput(unittest.TestCase):

    def test_valid_input(self):
        data = SearchHotelsInput(
            name="اسپیناس",
            city="تهران",
            star_rating=5,
        )

        self.assertEqual(data.name, "اسپیناس")
        self.assertEqual(data.city, "تهران")
        self.assertEqual(data.star_rating, 5)

    def test_invalid_star_rating(self):
        with self.assertRaises(ValidationError):
            SearchHotelsInput(star_rating=8)


class TestSearchRoomsInput(unittest.TestCase):

    def test_valid_input(self):
        data = SearchRoomsInput(
            hotel_name="اسپیناس",
            city="تهران",
            min_capacity=2,
            max_price=150,
        )

        self.assertEqual(data.min_capacity, 2)
        self.assertEqual(data.max_price, 150.0)

    def test_invalid_capacity(self):
        with self.assertRaises(ValidationError):
            SearchRoomsInput(min_capacity=0)

    def test_invalid_price(self):
        with self.assertRaises(ValidationError):
            SearchRoomsInput(max_price=-1)


class TestCheckRoomAvailabilityInput(unittest.TestCase):

    def test_valid_input(self):
        data = CheckRoomAvailabilityInput(
            check_in="2026-09-10",
            check_out="2026-09-15",
            city="تهران",
            min_capacity=2,
        )

        self.assertEqual(data.check_in, date(2026, 9, 10))
        self.assertEqual(data.check_out, date(2026, 9, 15))

    def test_invalid_date_range(self):
        with self.assertRaises(ValidationError):
            CheckRoomAvailabilityInput(
                check_in="2026-09-15",
                check_out="2026-09-10",
            )

    def test_same_check_in_and_check_out(self):
        with self.assertRaises(ValidationError):
            CheckRoomAvailabilityInput(
                check_in="2026-09-10",
                check_out="2026-09-10",
            )

    def test_invalid_date_format(self):
        with self.assertRaises(ValidationError):
            CheckRoomAvailabilityInput(
                check_in="2026/09/10",
                check_out="2026-09-15",
            )


class TestGetCustomerBookingsInput(unittest.TestCase):

    def test_valid_input(self):
        data = GetCustomerBookingsInput(
            first_name="رضا",
            last_name="حسینی",
        )

        self.assertEqual(data.first_name, "رضا")
        self.assertEqual(data.last_name, "حسینی")

    def test_empty_name(self):
        with self.assertRaises(ValidationError):
            GetCustomerBookingsInput(first_name="   ")


class TestGetBookingInput(unittest.TestCase):

    def test_valid_input(self):
        data = GetBookingInput(booking_id=1)

        self.assertEqual(data.booking_id, 1)

    def test_invalid_id(self):
        with self.assertRaises(ValidationError):
            GetBookingInput(booking_id=0)


if __name__ == "__main__":
    unittest.main()