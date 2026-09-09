"""
Run with:
    python -m agent.tests.phase18.test_sql_tools_formatter
"""
from agent.tools.sql_tools import (
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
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


def test_search_hotels() -> None:
    result = search_hotels.invoke(
        {
            "city": "Tehran",
            "star_rating": 5,
        }
    )

    check(
        "search_hotels returns formatted text",
        isinstance(result, str),
    )

    check(
        "search_hotels contains hotel name",
        "هتل اسپیناس پالاس" in result,
    )

    check(
        "search_hotels contains star rating",
        "درجه: 5" in result,
    )


def test_search_rooms() -> None:
    result = search_rooms.invoke(
        {
            "city": "Tehran",
            "min_capacity": 3,
            "max_price": 200,
        }
    )

    check(
        "search_rooms returns formatted text",
        isinstance(result, str),
    )

    check(
        "search_rooms preserves price",
        "قیمت در شب: 180.0" in result,
    )

    check(
        "search_rooms does not invent currency",
        "ریال" not in result and "تومان" not in result,
    )


def test_check_room_availability() -> None:
    result = check_room_availability.invoke(
        {
            "check_in": "2026-09-18",
            "check_out": "2026-09-21",
            "city": "Tehran",
        }
    )

    check(
        "check_room_availability returns formatted text",
        isinstance(result, str),
    )

    check(
        "check_room_availability contains room information",
        "شماره اتاق:" in result,
    )

    check(
        "check_room_availability preserves price",
        "قیمت در شب:" in result,
    )


def test_get_customer_bookings() -> None:
    result = get_customer_bookings.invoke(
        {
            "first_name": "زهرا",
            "last_name": "احمدی",
        }
    )

    check(
        "get_customer_bookings returns formatted text",
        isinstance(result, str),
    )

    check(
        "get_customer_bookings preserves customer",
        "زهرا احمدی" in result,
    )

    check(
        "get_customer_bookings preserves booking date",
        "2026-09-01" in result,
    )

    check(
        "get_customer_bookings preserves check-in date",
        "2026-09-05" in result,
    )

    check(
        "get_customer_bookings preserves check-out date",
        "2026-09-10" in result,
    )

    check(
        "get_customer_bookings does not convert dates",
        "May" not in result and "می" not in result,
    )


def test_get_booking() -> None:
    result = get_booking.invoke(
        {
            "booking_id": 1,
        }
    )

    check(
        "get_booking returns formatted text",
        isinstance(result, str),
    )

    check(
        "get_booking preserves booking ID",
        "کد رزرو: 1" in result,
    )

    check(
        "get_booking preserves customer",
        "نام مشتری: علی محمدی" in result,
    )

    check(
        "get_booking preserves price",
        "قیمت در شب: 80.0" in result,
    )

    check(
        "get_booking preserves booking date",
        "2026-07-28" in result,
    )

    check(
        "get_booking preserves check-in date",
        "2026-08-07" in result,
    )

    check(
        "get_booking preserves check-out date",
        "2026-08-12" in result,
    )

    check(
        "get_booking does not invent currency",
        "ریال" not in result and "تومان" not in result,
    )


def test_missing_booking() -> None:
    result = get_booking.invoke(
        {
            "booking_id": 999999,
        }
    )

    check(
        "missing booking returns expected message",
        result == "رزرو موردنظر پیدا نشد.",
    )


def main() -> None:
    print("=" * 60)
    print("LangChain SQL Tool Formatter Tests")
    print("=" * 60)

    test_search_hotels()
    test_search_rooms()
    test_check_room_availability()
    test_get_customer_bookings()
    test_get_booking()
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