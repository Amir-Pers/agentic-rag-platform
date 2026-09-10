from datetime import date, datetime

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


class WeatherCurrentResult(BaseModel):
    temperature_2m: float
    relative_humidity_2m: float
    weather_code: int
    wind_speed_10m: float


class WeatherDailyResult(BaseModel):
    time: list[str]
    weather_code: list[int]
    temperature_2m_max: list[float]
    temperature_2m_min: list[float]
    precipitation_sum: list[float]
    precipitation_probability_max: list[float]


class WeatherResult(BaseModel):
    city: str
    latitude: float
    longitude: float
    timezone: str
    current: WeatherCurrentResult
    daily: WeatherDailyResult