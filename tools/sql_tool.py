from datetime import date
from decimal import Decimal

from database.executor import execute_query
from database.queries import (
    search_hotels as build_search_hotels_query,
    search_rooms as build_search_rooms_query,
    check_room_availability as build_availability_query,
    get_customer_bookings as build_customer_bookings_query,
    get_booking as build_get_booking_query,
)

from tools.schemas import (
    HotelResult,
    RoomResult,
    AvailabilityResult,
    CustomerBookingResult,
    BookingResult,
)

from tools.validation import (
    SearchHotelsInput,
    SearchRoomsInput,
    CheckRoomAvailabilityInput,
    GetCustomerBookingsInput,
    GetBookingInput,
)



def search_hotels(
    name: str | None = None,
    city: str | None = None,
    star_rating: int | None = None,
) -> list[HotelResult]:
    """
    Search hotels using optional filters.
    """

    validated = SearchHotelsInput(
        name=name,
        city=city,
        star_rating=star_rating,
    )

    query, params = build_search_hotels_query(
        name=validated.name,
        city=validated.city,
        star_rating=validated.star_rating,
    )

    rows = execute_query(query, params)

    return [
        HotelResult(
            id=row[0],
            name=row[1],
            city=row[2],
            star_rating=row[3],
        )
        for row in rows
    ]


def search_rooms(
    hotel_name: str | None = None,
    city: str | None = None,
    min_capacity: int | None = None,
    max_price: float | None = None,
) -> list[RoomResult]:
    """
    Search rooms using optional filters.
    """

    validated = SearchRoomsInput(
        hotel_name=hotel_name,
        city=city,
        min_capacity=min_capacity,
        max_price=max_price,
    )

    query, params = build_search_rooms_query(
        hotel_name=validated.hotel_name,
        city=validated.city,
        min_capacity=validated.min_capacity,
        max_price=validated.max_price,
    )

    rows = execute_query(query, params)

    return [
        RoomResult(
            id=row[0],
            hotel_id=row[1],
            hotel_name=row[2],
            city=row[3],
            room_number=row[4],
            capacity=row[5],
            price_per_night=float(row[6]),
        )
        for row in rows
    ]


def check_room_availability(
    check_in: str,
    check_out: str,
    hotel_name: str | None = None,
    city: str | None = None,
    min_capacity: int | None = None,
) -> list[AvailabilityResult]:
    """
    Find available rooms for a given date range.
    """

    validated = CheckRoomAvailabilityInput(
        check_in=check_in,
        check_out=check_out,
        hotel_name=hotel_name,
        city=city,
        min_capacity=min_capacity,
    )

    query, params = build_availability_query(
        check_in=validated.check_in,
        check_out=validated.check_out,
        hotel_name=validated.hotel_name,
        city=validated.city,
        min_capacity=validated.min_capacity,
    )

    rows = execute_query(query, params)

    return [
        AvailabilityResult(
            room_id=row[0],
            hotel_id=row[1],
            hotel_name=row[2],
            city=row[3],
            room_number=row[4],
            capacity=row[5],
            price_per_night=float(row[6]),
        )
        for row in rows
    ]


def get_customer_bookings(
    first_name: str | None = None,
    last_name: str | None = None,
) -> list[CustomerBookingResult]:
    """
    Retrieve customer bookings using optional name filters.
    """

    validated = GetCustomerBookingsInput(
        first_name=first_name,
        last_name=last_name,
    )

    query, params = build_customer_bookings_query(
        first_name=validated.first_name,
        last_name=validated.last_name,
    )

    rows = execute_query(query, params)

    return [
        CustomerBookingResult(
            booking_id=row[0],
            customer=row[1],
            hotel=row[2],
            room_number=row[3],
            booking_date=row[4],
            check_in=row[5],
            check_out=row[6],
        )
        for row in rows
    ]


def get_booking(
    booking_id: int,
) -> BookingResult | None:
    """
    Retrieve a booking by its ID.

    Returns None when the booking does not exist.
    """

    validated = GetBookingInput(
        booking_id=booking_id,
    )

    query, params = build_get_booking_query(
        validated.booking_id,
    )

    rows = execute_query(query, params)

    if not rows:
        return None

    row = rows[0]

    return BookingResult(
        booking_id=row[0],
        customer_id=row[1],
        first_name=row[2],
        last_name=row[3],
        hotel_id=row[4],
        hotel_name=row[5],
        city=row[6],
        room_id=row[7],
        room_number=row[8],
        capacity=row[9],
        price_per_night=float(row[10]),
        booking_date=row[11],
        check_in=row[12],
        check_out=row[13],
    )