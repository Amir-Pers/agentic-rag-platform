from __future__ import annotations

from collections.abc import Sequence

from tools.formatters.dates import format_date
from tools.schemas import (
    AvailabilityResult,
    BookingResult,
    CustomerBookingResult,
    HotelResult,
    RoomResult,
)


CURRENCY = "دلار"

NO_RESULTS_MESSAGE = "هیچ نتیجه‌ای پیدا نشد."
BOOKING_NOT_FOUND_MESSAGE = "رزرو موردنظر پیدا نشد."


def format_hotels(hotels: Sequence[HotelResult]) -> str:
    """
    Format hotel search results without modifying factual values.
    """

    if not hotels:
        return NO_RESULTS_MESSAGE

    lines = ["نتایج هتل‌ها:"]

    for index, hotel in enumerate(hotels, start=1):
        lines.extend(
            [
                f"{index}. نام هتل: {hotel.name}",
                f"   شهر: {hotel.city}",
                f"   درجه: {hotel.star_rating}",
                f"   شناسه هتل: {hotel.id}",
            ]
        )

    return "\n".join(lines)


def format_rooms(rooms: Sequence[RoomResult]) -> str:
    """
    Format room search results without modifying factual values.
    """

    if not rooms:
        return NO_RESULTS_MESSAGE

    lines = ["نتایج اتاق‌ها:"]

    for index, room in enumerate(rooms, start=1):
        lines.extend(
            [
                f"{index}. هتل: {room.hotel_name}",
                f"   شهر: {room.city}",
                f"   شماره اتاق: {room.room_number}",
                f"   ظرفیت: {room.capacity}",
                f"   قیمت در شب: {room.price_per_night} {CURRENCY}",
                f"   شناسه اتاق: {room.id}",
                f"   شناسه هتل: {room.hotel_id}",
            ]
        )

    return "\n".join(lines)


def format_availability(
    rooms: Sequence[AvailabilityResult],
) -> str:
    """
    Format room availability results without modifying factual values.
    """

    if not rooms:
        return NO_RESULTS_MESSAGE

    lines = ["اتاق‌های موجود:"]

    for index, room in enumerate(rooms, start=1):
        lines.extend(
            [
                f"{index}. هتل: {room.hotel_name}",
                f"   شهر: {room.city}",
                f"   شماره اتاق: {room.room_number}",
                f"   ظرفیت: {room.capacity}",
                f"   قیمت در شب: {room.price_per_night} {CURRENCY}",
                f"   شناسه اتاق: {room.room_id}",
                f"   شناسه هتل: {room.hotel_id}",
            ]
        )

    return "\n".join(lines)


def format_customer_bookings(
    bookings: Sequence[CustomerBookingResult],
    locale: str = "fa-IR",
) -> str:
    """
    Format customer booking results without modifying factual values.
    """

    if not bookings:
        return NO_RESULTS_MESSAGE

    lines = ["رزروهای مشتری:"]

    for index, booking in enumerate(bookings, start=1):
        lines.extend(
            [
                f"{index}. کد رزرو: {booking.booking_id}",
                f"   مشتری: {booking.customer}",
                f"   هتل: {booking.hotel}",
                f"   شماره اتاق: {booking.room_number}",
                f"   تاریخ رزرو: {format_date(str(booking.booking_date), locale=locale)}",
                f"   تاریخ ورود: {format_date(str(booking.check_in), locale=locale)}",
                f"   تاریخ خروج: {format_date(str(booking.check_out), locale=locale)}",
            ]
        )

    return "\n".join(lines)


def format_booking(
    booking: BookingResult | None,
    locale: str = "fa-IR",
) -> str:
    """
    Format a single booking result without modifying factual values.
    """
    if booking is None:
        return BOOKING_NOT_FOUND_MESSAGE

    lines = [
        f"کد رزرو: {booking.booking_id}",
        f"شناسه مشتری: {booking.customer_id}",
        f"نام مشتری: {booking.first_name} {booking.last_name}",
        f"شناسه هتل: {booking.hotel_id}",
        f"هتل: {booking.hotel_name}",
        f"شهر: {booking.city}",
        f"شناسه اتاق: {booking.room_id}",
        f"شماره اتاق: {booking.room_number}",
        f"ظرفیت: {booking.capacity}",
        f"قیمت در شب: {booking.price_per_night} {CURRENCY}",
        f"تاریخ رزرو: {format_date(str(booking.booking_date), locale=locale)}",
        f"تاریخ ورود: {format_date(str(booking.check_in), locale=locale)}",
        f"تاریخ خروج: {format_date(str(booking.check_out), locale=locale)}",
    ]

    return "\n".join(lines)