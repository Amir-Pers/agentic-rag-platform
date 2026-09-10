from tools.weather.cities import CITIES
from tools.weather.geocoding import geocode_city


def normalize_city_name(city: str) -> str:
    return (
        city.strip()
        .replace("ي", "ی")
        .replace("ى", "ی")
        .replace("ك", "ک")
    )


def resolve_city(city: str) -> tuple[float, float]:
    """
    Resolve a city name to latitude and longitude.

    Known cities are resolved from the local CITIES mapping.
    Unknown cities fall back to the geocoding API.
    """
    if not city or not city.strip():
        raise ValueError("city must not be empty")

    city = normalize_city_name(city)

    if city in CITIES:
        return CITIES[city]

    location = geocode_city(city)

    return (
        location["latitude"],
        location["longitude"],
    )