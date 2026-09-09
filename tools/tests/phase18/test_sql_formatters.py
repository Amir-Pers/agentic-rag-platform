"""
Run with:
    python -m tools.tests.phase18.test_sql_formatters
"""

from datetime import date

from tools.formatters.sql import (
    format_availability,
    format_booking,
    format_customer_bookings,
    format_hotels,
    format_rooms,
)
from tools.schemas import (
    AvailabilityResult,
    BookingResult,
    CustomerBookingResult,
    HotelResult,
    RoomResult,
)


passed = 0
failed = 0


def check(name: str, condition: bool) -> None:
    global passed, failed

    if condition:
        print(f"[PASS] {name}")
        passed += 1
    else:
        print(f"[FAIL] {name}")
        failed += 1


def test_format_hotels() -> None:
    hotels = [
        HotelResult(
            id=1,
            name="هتل اسپیناس پالاس",
            city="تهران",
            star_rating=5,
        ),
        HotelResult(
            id=2,
            name="هتل پارسیان آزادی",
            city="تهران",
            star_rating=5,
        ),
    ]

    result = format_hotels(hotels)

    check(
        "format_hotels contains first hotel",
        "هتل اسپیناس پالاس" in result,
    )

    check(
        "format_hotels contains second hotel",
        "هتل پارسیان آزادی" in result,
    )

    check(
        "format_hotels preserves star rating",
        "درجه: 5" in result,
    )

    check(
        "format_hotels preserves hotel ID",
        "شناسه هتل: 1" in result,
    )


def test_format_rooms() -> None:
    rooms = [
        RoomResult(
            id=10,
            hotel_id=1,
            hotel_name="هتل اسپیناس پالاس",
            city="تهران",
            room_number="101",
            capacity=3,
            price_per_night=180.0,
        )
    ]

    result = format_rooms(rooms)

    check(
        "format_rooms preserves room number",
        "شماره اتاق: 101" in result,
    )

    check(
        "format_rooms preserves capacity",
        "ظرفیت: 3" in result,
    )

    check(
        "format_rooms preserves price",
        "قیمت در شب: 180.0" in result,
    )

    check(
        "format_rooms does not invent currency",
        "ریال" not in result and "تومان" not in result,
    )

    check(
        "format_rooms preserves room ID",
        "شناسه اتاق: 10" in result,
    )


def test_format_availability() -> None:
    rooms = [
        AvailabilityResult(
            room_id=10,
            hotel_id=1,
            hotel_name="هتل اسپیناس پالاس",
            city="تهران",
            room_number="101",
            capacity=3,
            price_per_night=180.0,
        )
    ]

    result = format_availability(rooms)

    check(
        "format_availability contains hotel",
        "هتل اسپیناس پالاس" in result,
    )

    check(
        "format_availability preserves room number",
        "شماره اتاق: 101" in result,
    )

    check(
        "format_availability preserves price",
        "قیمت در شب: 180.0" in result,
    )

    check(
        "format_availability does not add interpretation",
        "محاسبه شده" not in result,
    )


def test_format_customer_bookings() -> None:
    bookings = [
        CustomerBookingResult(
            booking_id=1,
            customer="زهرا احمدی",
            hotel="هتل اسپیناس پالاس",
            room_number="101",
            booking_date=date(2026, 9, 1),
            check_in=date(2026, 9, 5),
            check_out=date(2026, 9, 10),
        )
    ]

    result = format_customer_bookings(bookings)

    check(
        "format_customer_bookings preserves booking ID",
        "کد رزرو: 1" in result,
    )

    check(
        "format_customer_bookings preserves customer",
        "زهرا احمدی" in result,
    )

    check(
        "format_customer_bookings preserves booking date",
        "تاریخ رزرو: 2026-09-01" in result,
    )

    check(
        "format_customer_bookings preserves check-in date",
        "تاریخ ورود: 2026-09-05" in result,
    )

    check(
        "format_customer_bookings preserves check-out date",
        "تاریخ خروج: 2026-09-10" in result,
    )

    check(
        "format_customer_bookings does not convert dates",
        "می" not in result and "May" not in result,
    )


def test_format_booking() -> None:
    booking = BookingResult(
        booking_id=1,
        customer_id=1,
        first_name="علی",
        last_name="محمدی",
        hotel_id=1,
        hotel_name="هتل اسپیناس پالاس",
        city="تهران",
        room_id=1,
        room_number="101",
        capacity=1,
        price_per_night=80.0,
        booking_date=date(2026, 7, 28),
        check_in=date(2026, 8, 7),
        check_out=date(2026, 8, 12),
    )

    result = format_booking(booking)

    check(
        "format_booking preserves booking ID",
        "کد رزرو: 1" in result,
    )

    check(
        "format_booking preserves customer name",
        "نام مشتری: علی محمدی" in result,
    )

    check(
        "format_booking preserves hotel",
        "هتل: هتل اسپیناس پالاس" in result,
    )

    check(
        "format_booking preserves room number",
        "شماره اتاق: 101" in result,
    )

    check(
        "format_booking preserves capacity",
        "ظرفیت: 1" in result,
    )

    check(
        "format_booking preserves price",
        "قیمت در شب: 80.0" in result,
    )

    check(
        "format_booking preserves booking date",
        "تاریخ رزرو: 2026-07-28" in result,
    )

    check(
        "format_booking preserves check-in date",
        "تاریخ ورود: 2026-08-07" in result,
    )

    check(
        "format_booking preserves check-out date",
        "تاریخ خروج: 2026-08-12" in result,
    )

    check(
        "format_booking does not invent currency",
        "ریال" not in result and "تومان" not in result,
    )


def test_empty_results() -> None:
    check(
        "empty hotels",
        format_hotels([]) == "هیچ نتیجه‌ای پیدا نشد.",
    )

    check(
        "empty rooms",
        format_rooms([]) == "هیچ نتیجه‌ای پیدا نشد.",
    )

    check(
        "empty availability",
        format_availability([]) == "هیچ نتیجه‌ای پیدا نشد.",
    )

    check(
        "empty customer bookings",
        format_customer_bookings([]) == "هیچ نتیجه‌ای پیدا نشد.",
    )


def test_missing_booking() -> None:
    check(
        "missing booking",
        format_booking(None) == "رزرو موردنظر پیدا نشد.",
    )


def main() -> None:
    print("=" * 60)
    print("SQL Formatter Tests")
    print("=" * 60)

    test_format_hotels()
    test_format_rooms()
    test_format_availability()
    test_format_customer_bookings()
    test_format_booking()
    test_empty_results()
    test_missing_booking()

    print()
    print("=" * 60)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total: {passed + failed}")
    print("=" * 60)

    if failed == 0:
        print("All tests passed.")
    else:
        print("Some tests failed.")


if __name__ == "__main__":
    main()