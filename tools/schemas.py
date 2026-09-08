from datetime import date

from pydantic import BaseModel


class HotelResult(BaseModel):
    id: int
    name: str
    city: str
    star_rating: int


class RoomResult(BaseModel):
    id: int
    hotel_id: int
    hotel_name: str
    city: str
    room_number: str
    capacity: int
    price_per_night: float


class AvailabilityResult(BaseModel):
    room_id: int
    hotel_id: int
    hotel_name: str
    city: str
    room_number: str
    capacity: int
    price_per_night: float


class CustomerBookingResult(BaseModel):
    booking_id: int
    customer: str
    hotel: str
    room_number: str
    booking_date: date
    check_in: date
    check_out: date


class BookingResult(BaseModel):
    booking_id: int
    customer_id: int
    first_name: str
    last_name: str
    hotel_id: int
    hotel_name: str
    city: str
    room_id: int
    room_number: str
    capacity: int
    price_per_night: float
    booking_date: date
    check_in: date
    check_out: date