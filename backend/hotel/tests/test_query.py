from datetime import date, timedelta
from decimal import Decimal

from django.test import TestCase

from hotel.models import Booking, Customer, Hotel, Room
from hotel.services.hotel_queries import (
    check_room_availability,
    get_booking,
    get_customer_bookings,
    search_hotels,
    search_rooms,
)


class DatabaseOperationsTestCase(TestCase):

    @classmethod
    def setUpTestData(cls):
        cls.hotel_tehran = Hotel.objects.create(
            name="هتل تست تهران",
            city="تهران",
            star_rating=5,
            phone="+98-21-11111111",
            email="tehran@test.com",
        )

        cls.hotel_mashhad = Hotel.objects.create(
            name="هتل تست مشهد",
            city="مشهد",
            star_rating=4,
            phone="+98-51-22222222",
            email="mashhad@test.com",
        )

        cls.room_101 = Room.objects.create(
            hotel=cls.hotel_tehran,
            room_number="101",
            capacity=1,
            price_per_night=Decimal("80.00"),
        )

        cls.room_102 = Room.objects.create(
            hotel=cls.hotel_tehran,
            room_number="102",
            capacity=2,
            price_per_night=Decimal("120.00"),
        )

        cls.room_201 = Room.objects.create(
            hotel=cls.hotel_tehran,
            room_number="201",
            capacity=4,
            price_per_night=Decimal("250.00"),
        )

        cls.room_301 = Room.objects.create(
            hotel=cls.hotel_mashhad,
            room_number="301",
            capacity=3,
            price_per_night=Decimal("180.00"),
        )

        cls.customer = Customer.objects.create(
            first_name="علی",
            last_name="محمدی",
        )

        cls.other_customer = Customer.objects.create(
            first_name="زهرا",
            last_name="احمدی",
        )

        today = date.today()

        cls.past_booking = Booking.objects.create(
            customer=cls.customer,
            room=cls.room_101,
            booking_date=today - timedelta(days=30),
            check_in=today - timedelta(days=20),
            check_out=today - timedelta(days=15),
        )

        cls.current_booking = Booking.objects.create(
            customer=cls.customer,
            room=cls.room_102,
            booking_date=today - timedelta(days=5),
            check_in=today - timedelta(days=2),
            check_out=today + timedelta(days=3),
        )

        cls.future_booking = Booking.objects.create(
            customer=cls.other_customer,
            room=cls.room_201,
            booking_date=today - timedelta(days=5),
            check_in=today + timedelta(days=10),
            check_out=today + timedelta(days=15),
        )

    # ---------------------------------------------------------
    # search_hotels
    # ---------------------------------------------------------

    def test_search_hotels_by_city(self):
        results = search_hotels(city="تهران")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "هتل تست تهران")

    def test_search_hotels_by_name(self):
        results = search_hotels(name="تهران")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["city"], "تهران")

    def test_search_hotels_by_star_rating(self):
        results = search_hotels(star_rating=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "هتل تست تهران")

    def test_search_hotels_with_combined_filters(self):
        results = search_hotels(
            city="تهران",
            star_rating=5,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["name"],
            "هتل تست تهران",
        )

    def test_search_hotels_returns_empty_for_no_match(self):
        results = search_hotels(city="شیراز")

        self.assertEqual(results, [])

    # ---------------------------------------------------------
    # search_rooms
    # ---------------------------------------------------------

    def test_search_rooms_by_hotel(self):
        results = search_rooms(
            hotel_name="هتل تست تهران",
        )

        self.assertEqual(len(results), 3)

    def test_search_rooms_by_city(self):
        results = search_rooms(city="مشهد")

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["room_number"],
            "301",
        )

    def test_search_rooms_by_min_capacity(self):
        results = search_rooms(
            hotel_name="هتل تست تهران",
            min_capacity=3,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["room_number"],
            "201",
        )

    def test_search_rooms_by_max_price(self):
        results = search_rooms(
            hotel_name="هتل تست تهران",
            max_price=150,
        )

        self.assertEqual(len(results), 2)

        room_numbers = {
            room["room_number"]
            for room in results
        }

        self.assertEqual(
            room_numbers,
            {"101", "102"},
        )

    def test_search_rooms_with_combined_filters(self):
        results = search_rooms(
            city="تهران",
            min_capacity=2,
            max_price=200,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["room_number"],
            "102",
        )

    # ---------------------------------------------------------
    # check_room_availability
    # ---------------------------------------------------------

    def test_room_is_available_when_booking_is_in_the_past(self):
        today = date.today()

        results = check_room_availability(
            hotel_name="هتل تست تهران",
            check_in=today + timedelta(days=1),
            check_out=today + timedelta(days=3),
        )

        room_numbers = {
            room["room_number"]
            for room in results
        }

        self.assertIn("101", room_numbers)

    def test_room_is_unavailable_when_booking_overlaps(self):
        today = date.today()

        results = check_room_availability(
            hotel_name="هتل تست تهران",
            check_in=today + timedelta(days=1),
            check_out=today + timedelta(days=2),
        )

        room_numbers = {
            room["room_number"]
            for room in results
        }

        self.assertNotIn("102", room_numbers)

    def test_future_booking_does_not_block_room_before_check_in(self):
        today = date.today()

        results = check_room_availability(
            hotel_name="هتل تست تهران",
            check_in=today + timedelta(days=5),
            check_out=today + timedelta(days=7),
        )

        room_numbers = {
            room["room_number"]
            for room in results
        }

        self.assertIn("201", room_numbers)

    def test_room_is_available_when_new_check_in_equals_existing_check_out(self):
        today = date.today()

        results = check_room_availability(
            hotel_name="هتل تست تهران",
            check_in=today + timedelta(days=3),
            check_out=today + timedelta(days=5),
        )

        room_numbers = {
            room["room_number"]
            for room in results
        }

        self.assertIn("102", room_numbers)

    def test_invalid_date_range_raises_error(self):
        today = date.today()

        with self.assertRaises(ValueError):
            check_room_availability(
                hotel_name="هتل تست تهران",
                check_in=today + timedelta(days=5),
                check_out=today + timedelta(days=3),
            )

    # ---------------------------------------------------------
    # get_customer_bookings
    # ---------------------------------------------------------

    def test_get_customer_bookings_by_full_name(self):
        results = get_customer_bookings(
            first_name="علی",
            last_name="محمدی",
        )

        self.assertEqual(len(results), 2)

        booking_ids = {
            booking["booking_id"]
            for booking in results
        }

        self.assertEqual(
            booking_ids,
            {
                self.current_booking.id,
                self.past_booking.id,
            },
        )

    def test_get_customer_bookings_by_partial_last_name(self):
        results = get_customer_bookings(
            last_name="محمد",
        )

        self.assertEqual(len(results), 2)

    def test_get_customer_bookings_returns_empty_for_unknown_customer(self):
        results = get_customer_bookings(
            first_name="مشتری",
            last_name="وجودندارد",
        )

        self.assertEqual(results, [])

    # ---------------------------------------------------------
    # get_booking
    # ---------------------------------------------------------

    def test_get_existing_booking(self):
        result = get_booking(
            self.current_booking.id,
        )

        self.assertIsNotNone(result)

        self.assertEqual(
            result["booking_id"],
            self.current_booking.id,
        )

        self.assertEqual(
            result["customer"]["first_name"],
            "علی",
        )

        self.assertEqual(
            result["customer"]["last_name"],
            "محمدی",
        )

        self.assertEqual(
            result["hotel"]["name"],
            "هتل تست تهران",
        )

        self.assertEqual(
            result["room"]["room_number"],
            "102",
        )

    def test_get_non_existing_booking_returns_none(self):
        result = get_booking(999999)

        self.assertIsNone(result)