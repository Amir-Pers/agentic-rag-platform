from __future__ import annotations

from langchain_core.tools import tool
from psycopg import Error as PsycopgError
from psycopg_pool import PoolTimeout

from tools.formatters.sql import (
    format_availability,
    format_booking,
    format_customer_bookings,
    format_hotels,
    format_rooms,
)

from tools.sql_tool import (
    search_hotels as _search_hotels,
    search_rooms as _search_rooms,
    check_room_availability as _check_room_availability,
    get_customer_bookings as _get_customer_bookings,
    get_booking as _get_booking,
)


def _format_database_error() -> str:
    return (
        "خطا در دسترسی به پایگاه داده: "
        "پایگاه داده در حال حاضر در دسترس نیست."
    )


def _format_sql_error() -> str:
    return (
        "خطا در اجرای درخواست پایگاه داده: "
        "پایگاه داده نتوانست درخواست را پردازش کند."
    )


@tool
def search_hotels(
    name: str | None = None,
    city: str | None = None,
    star_rating: int | None = None,
) -> str:
    """Search hotels by name, city, or star rating.

    Use this tool when the user asks about hotels,
    hotel locations, hotel names, or hotel star ratings.
    """

    try:
        results = _search_hotels(
            name=name,
            city=city,
            star_rating=star_rating,
        )

        return format_hotels(results)

    except PoolTimeout:
        return _format_database_error()

    except PsycopgError:
        return _format_sql_error()


@tool
def search_rooms(
    hotel_name: str | None = None,
    city: str | None = None,
    min_capacity: int | None = None,
    max_price: float | None = None,
) -> str:
    """Search hotel rooms using hotel name, city, capacity,
    or maximum price.

    Use this tool when the user asks about available room
    types, room capacity, or room prices.
    """

    try:
        results = _search_rooms(
            hotel_name=hotel_name,
            city=city,
            min_capacity=min_capacity,
            max_price=max_price,
        )

        return format_rooms(results)

    except PoolTimeout:
        return _format_database_error()

    except PsycopgError:
        return _format_sql_error()


@tool
def check_room_availability(
    check_in: str,
    check_out: str,
    hotel_name: str | None = None,
    city: str | None = None,
    min_capacity: int | None = None,
) -> str:
    """Check room availability for a date range.

    Use this tool when the user asks whether rooms are
    available between specific check-in and check-out dates.
    """

    try:
        results = _check_room_availability(
            check_in=check_in,
            check_out=check_out,
            hotel_name=hotel_name,
            city=city,
            min_capacity=min_capacity,
        )

        return format_availability(results)

    except ValueError as exc:
        return f"خطا در تاریخ‌های ورودی: {exc}"

    except PoolTimeout:
        return _format_database_error()

    except PsycopgError:
        return _format_sql_error()


@tool
def get_customer_bookings(
    first_name: str | None = None,
    last_name: str | None = None,
) -> str:
    """Search customer bookings by first name or last name.

    Use this tool when the user asks about a customer's
    hotel reservations or booking history.
    """

    try:
        results = _get_customer_bookings(
            first_name=first_name,
            last_name=last_name,
        )

        return format_customer_bookings(results)

    except PoolTimeout:
        return _format_database_error()

    except PsycopgError:
        return _format_sql_error()


@tool
def get_booking(
    booking_id: int,
) -> str:
    """Get detailed information about a specific booking.

    Use this tool when the user provides or asks about
    a specific booking ID.
    """

    try:
        result = _get_booking(
            booking_id=booking_id,
        )

        return format_booking(result)

    except PoolTimeout:
        return _format_database_error()

    except PsycopgError:
        return _format_sql_error()


SQL_TOOLS = [
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
]