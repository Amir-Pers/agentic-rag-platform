from __future__ import annotations

from tools.weather.city_resolver import resolve_city
from tools.weather.forecast import get_forecast


def get_weather(
    city: str,
    forecast_days: int = 3,
) -> dict:
    """
    Get current weather and daily forecast for a city.

    The city name is resolved to latitude/longitude first,
    then the forecast is fetched from Open-Meteo.
    """

    if not city or not city.strip():
        raise ValueError("city must not be empty")

    city = city.strip()

    latitude, longitude = resolve_city(city)

    forecast = get_forecast(
        latitude=latitude,
        longitude=longitude,
        forecast_days=forecast_days,
    )

    return {
        "city": city,
        "latitude": forecast["latitude"],
        "longitude": forecast["longitude"],
        "timezone": forecast["timezone"],
        "current": forecast["current"],
        "daily": forecast["daily"],
    }