from datetime import date
import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_TEXT_LENGTH = 255


class SearchHotelsInput(BaseModel):
    """
    Input schema for searching hotels.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    city: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    star_rating: int | None = Field(
        default=None,
        ge=1,
        le=7,
    )

    @field_validator("name", "city")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value == "":
            raise ValueError("value cannot be empty.")
        return value


class SearchRoomsInput(BaseModel):
    """
    Input schema for searching rooms.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    hotel_name: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    city: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    min_capacity: int | None = Field(
        default=None,
        gt=0,
    )
    max_price: float | None = Field(
        default=None,
        ge=0,
    )

    @field_validator("hotel_name", "city")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value == "":
            raise ValueError("value cannot be empty.")
        return value

    @field_validator("max_price")
    @classmethod
    def validate_price(cls, value: float | None) -> float | None:
        if value is None:
            return None

        if not math.isfinite(value):
            raise ValueError("max_price must be a finite number.")

        if value < 0:
            raise ValueError(
                "max_price must be greater than or equal to 0."
            )

        return value


class CheckRoomAvailabilityInput(BaseModel):
    """
    Input schema for checking room availability.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    check_in: date
    check_out: date

    hotel_name: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    city: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    min_capacity: int | None = Field(
        default=None,
        gt=0,
    )

    @field_validator("hotel_name", "city")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value == "":
            raise ValueError("value cannot be empty.")
        return value

    @model_validator(mode="after")
    def validate_date_range(self):
        if self.check_in >= self.check_out:
            raise ValueError("check_in must be before check_out.")
        return self


class GetCustomerBookingsInput(BaseModel):
    """
    Input schema for retrieving customer bookings.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    first_name: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )
    last_name: str | None = Field(
        default=None,
        max_length=MAX_TEXT_LENGTH,
    )

    @field_validator("first_name", "last_name")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value == "":
            raise ValueError("value cannot be empty.")
        return value


class GetBookingInput(BaseModel):
    """
    Input schema for retrieving a booking by ID.
    """

    booking_id: int = Field(
        gt=0,
    )