"""
Run with:
    python -m unittest tools.tests.phase15.test_sql_tool -v
"""
import unittest
from datetime import date, timedelta

from pydantic import ValidationError

from tools.sql_tool import (
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
)


class TestSearchHotels(unittest.TestCase):

    def test_search_all_hotels(self):
        results = search_hotels()

        self.assertEqual(len(results), 10)

        for result in results:
            self.assertIsInstance(result.id, int)
            self.assertIsInstance(result.name, str)
            self.assertIsInstance(result.city, str)
            self.assertIsInstance(result.star_rating, int)

    def test_search_by_city(self):
        results = search_hotels(city="تهران")

        self.assertEqual(len(results), 2)

        for result in results:
            self.assertEqual(result.city, "تهران")

    def test_search_by_name(self):
        results = search_hotels(name="اسپیناس")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "هتل اسپیناس پالاس")

    def test_search_by_star_rating(self):
        results = search_hotels(star_rating=5)

        self.assertEqual(len(results), 9)

        for result in results:
            self.assertEqual(result.star_rating, 5)

    def test_invalid_star_rating(self):
        with self.assertRaises(ValidationError):
            search_hotels(star_rating=8)


class TestSearchRooms(unittest.TestCase):

    def test_search_all_rooms(self):
        results = search_rooms()

        self.assertEqual(len(results), 50)

        for result in results:
            self.assertIsInstance(result.id, int)
            self.assertIsInstance(result.hotel_id, int)
            self.assertIsInstance(result.hotel_name, str)
            self.assertIsInstance(result.city, str)
            self.assertIsInstance(result.room_number, str)
            self.assertIsInstance(result.capacity, int)
            self.assertIsInstance(result.price_per_night, float)

    def test_search_by_city(self):
        results = search_rooms(city="تهران")

        self.assertEqual(len(results), 16)

        for result in results:
            self.assertEqual(result.city, "تهران")

    def test_search_by_hotel(self):
        results = search_rooms(hotel_name="اسپیناس")

        self.assertEqual(len(results), 8)

        for result in results:
            self.assertEqual(result.hotel_name, "هتل اسپیناس پالاس")

    def test_search_by_capacity(self):
        results = search_rooms(min_capacity=4)

        self.assertEqual(len(results), 20)

        for result in results:
            self.assertGreaterEqual(result.capacity, 4)

    def test_search_by_max_price(self):
        results = search_rooms(max_price=150)

        self.assertEqual(len(results), 27)

        for result in results:
            self.assertLessEqual(result.price_per_night, 150.0)

    def test_invalid_capacity(self):
        with self.assertRaises(ValidationError):
            search_rooms(min_capacity=0)

    def test_invalid_price(self):
        with self.assertRaises(ValidationError):
            search_rooms(max_price=-1)


class TestCheckRoomAvailability(unittest.TestCase):

    def setUp(self):
        self.today = date.today()

    def test_current_availability(self):
        check_in = self.today
        check_out = self.today + timedelta(days=2)

        results = check_room_availability(
            check_in=check_in.isoformat(),
            check_out=check_out.isoformat(),
            hotel_name="اسپیناس",
        )

        self.assertEqual(len(results), 7)

        for result in results:
            self.assertIsInstance(result.room_id, int)
            self.assertIsInstance(result.hotel_id, int)
            self.assertIsInstance(result.hotel_name, str)
            self.assertIsInstance(result.city, str)
            self.assertIsInstance(result.room_number, str)
            self.assertIsInstance(result.capacity, int)
            self.assertIsInstance(result.price_per_night, float)

    def test_future_availability_excludes_booked_room(self):
        check_in = self.today + timedelta(days=10)
        check_out = self.today + timedelta(days=12)

        results = check_room_availability(
            check_in=check_in.isoformat(),
            check_out=check_out.isoformat(),
            hotel_name="اسپیناس",
        )

        room_numbers = [result.room_number for result in results]

        self.assertNotIn("103", room_numbers)

    def test_capacity_filter(self):
        check_in = self.today
        check_out = self.today + timedelta(days=2)

        results = check_room_availability(
            check_in=check_in.isoformat(),
            check_out=check_out.isoformat(),
            hotel_name="اسپیناس",
            min_capacity=3,
        )

        self.assertEqual(len(results), 4)

        for result in results:
            self.assertGreaterEqual(result.capacity, 3)

    def test_invalid_date_range(self):
        with self.assertRaises(ValidationError):
            check_room_availability(
                check_in="2026-09-15",
                check_out="2026-09-10",
            )


class TestGetCustomerBookings(unittest.TestCase):

    def test_get_all_bookings(self):
        results = get_customer_bookings()

        self.assertEqual(len(results), 14)

        for result in results:
            self.assertIsInstance(result.booking_id, int)
            self.assertIsInstance(result.customer, str)
            self.assertIsInstance(result.hotel, str)
            self.assertIsInstance(result.room_number, str)
            self.assertIsInstance(result.booking_date, date)
            self.assertIsInstance(result.check_in, date)
            self.assertIsInstance(result.check_out, date)

    def test_search_by_first_name(self):
        results = get_customer_bookings(first_name="رضا")

        self.assertEqual(len(results), 1)
        self.assertIn("رضا", results[0].customer)

    def test_search_by_last_name(self):
        results = get_customer_bookings(last_name="حسینی")

        self.assertEqual(len(results), 1)
        self.assertIn("حسینی", results[0].customer)

    def test_empty_name_is_invalid(self):
        with self.assertRaises(ValidationError):
            get_customer_bookings(first_name="   ")


class TestGetBooking(unittest.TestCase):

    def test_existing_booking(self):
        result = get_booking(1)

        self.assertIsNotNone(result)

        self.assertEqual(result.booking_id, 1)
        self.assertIsInstance(result.customer_id, int)
        self.assertIsInstance(result.first_name, str)
        self.assertIsInstance(result.last_name, str)
        self.assertIsInstance(result.hotel_id, int)
        self.assertIsInstance(result.hotel_name, str)
        self.assertIsInstance(result.city, str)
        self.assertIsInstance(result.room_id, int)
        self.assertIsInstance(result.room_number, str)
        self.assertIsInstance(result.capacity, int)
        self.assertIsInstance(result.price_per_night, float)
        self.assertIsInstance(result.booking_date, date)
        self.assertIsInstance(result.check_in, date)
        self.assertIsInstance(result.check_out, date)

    def test_non_existing_booking(self):
        result = get_booking(999999999)

        self.assertIsNone(result)

    def test_invalid_booking_id(self):
        with self.assertRaises(ValidationError):
            get_booking(0)


if __name__ == "__main__":
    unittest.main()