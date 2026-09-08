from __future__ import annotations

from tools.weather.cities import CITIES
from tools.weather.geocoding import geocode_city


def resolve_city(city: str) -> tuple[float, float]:
    """
    Resolve a city name to latitude and longitude.

    Known cities are resolved from the local CITIES mapping.
    Unknown cities fall back to the geocoding API.
    """
    if not city or not city.strip():
        raise ValueError("city must not be empty")

    city = city.strip()

    if city in CITIES:
        return CITIES[city]

    location = geocode_city(city)

    return (
        location["latitude"],
        location["longitude"],
    )