from __future__ import annotations

from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json


OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


class WeatherToolError(RuntimeError):
    """Raised when the weather API cannot provide a valid response."""


def get_weather(
    latitude: float,
    longitude: float,
    forecast_days: int = 3,
) -> dict:
    """
    Get current weather and daily forecast from Open-Meteo.

    Args:
        latitude: Geographic latitude.
        longitude: Geographic longitude.
        forecast_days: Number of forecast days, from 1 to 16.

    Returns:
        A normalized weather response.

    Raises:
        ValueError: If input values are invalid.
        WeatherToolError: If the weather API fails or returns invalid data.
    """

    if not -90 <= latitude <= 90:
        raise ValueError("latitude must be between -90 and 90")

    if not -180 <= longitude <= 180:
        raise ValueError("longitude must be between -180 and 180")

    if not 1 <= forecast_days <= 16:
        raise ValueError("forecast_days must be between 1 and 16")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "weather_code,"
            "wind_speed_10m"
        ),
        "daily": (
            "weather_code,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_sum"
        ),
        "forecast_days": forecast_days,
        "timezone": "auto",
    }

    url = f"{OPEN_METEO_URL}?{urlencode(params)}"

    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "hotel-agent/1.0",
        },
    )

    try:
        with urlopen(request, timeout=10) as response:
            if response.status != 200:
                raise WeatherToolError(
                    f"Weather API returned HTTP {response.status}"
                )

            data = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        raise WeatherToolError(
            f"Weather API returned HTTP {exc.code}"
        ) from exc

    except URLError as exc:
        raise WeatherToolError(
            "Could not connect to the weather API"
        ) from exc

    except TimeoutError as exc:
        raise WeatherToolError(
            "Weather API request timed out"
        ) from exc

    except json.JSONDecodeError as exc:
        raise WeatherToolError(
            "Weather API returned invalid JSON"
        ) from exc

    return _normalize_response(data)


def _normalize_response(data: dict) -> dict:
    """Normalize the Open-Meteo response for the Agent."""

    if "current" not in data:
        raise WeatherToolError(
            "Weather API response does not contain current weather"
        )

    if "daily" not in data:
        raise WeatherToolError(
            "Weather API response does not contain daily forecast"
        )

    current = data["current"]
    daily = data["daily"]

    forecast = []

    dates = daily.get("time", [])
    weather_codes = daily.get("weather_code", [])
    max_temperatures = daily.get("temperature_2m_max", [])
    min_temperatures = daily.get("temperature_2m_min", [])
    precipitation = daily.get("precipitation_sum", [])

    for index, date in enumerate(dates):
        forecast.append(
            {
                "date": date,
                "weather_code": weather_codes[index],
                "temperature_max": max_temperatures[index],
                "temperature_min": min_temperatures[index],
                "precipitation_sum": precipitation[index],
            }
        )

    return {
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
        "timezone": data.get("timezone"),
        "current": {
            "temperature": current.get("temperature_2m"),
            "relative_humidity": current.get("relative_humidity_2m"),
            "apparent_temperature": current.get("apparent_temperature"),
            "weather_code": current.get("weather_code"),
            "wind_speed": current.get("wind_speed_10m"),
        },
        "forecast": forecast,
    }