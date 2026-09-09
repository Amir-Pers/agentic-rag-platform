from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


OPEN_METEO_FORECAST_URL = (
    "https://api.open-meteo.com/v1/forecast"
)


class ForecastError(RuntimeError):
    """Raised when the Open-Meteo Forecast API fails."""


def get_forecast(
    latitude: float,
    longitude: float,
    forecast_days: int = 3,
) -> dict:
    """
    Get weather forecast from Open-Meteo.

    Args:
        latitude: WGS84 latitude.
        longitude: WGS84 longitude.
        forecast_days: Number of forecast days.

    Returns:
        Normalized weather forecast dictionary.

    Raises:
        ValueError: If coordinates or forecast_days are invalid.
        ForecastError: If the API request fails or returns invalid data.
    """

    if not isinstance(latitude, (int, float)):
        raise ValueError("latitude must be a number")

    if not isinstance(longitude, (int, float)):
        raise ValueError("longitude must be a number")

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
            "weather_code,"
            "wind_speed_10m"
        ),
        "daily": (
            "weather_code,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_sum,"
            "precipitation_probability_max"
        ),
        "forecast_days": forecast_days,
        "timezone": "auto",
    }

    url = f"{OPEN_METEO_FORECAST_URL}?{urlencode(params)}"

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
                raise ForecastError(
                    f"Forecast API returned HTTP {response.status}"
                )

            data = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as exc:
        raise ForecastError(
            f"Forecast API returned HTTP {exc.code}"
        ) from exc

    except URLError as exc:
        raise ForecastError(
            "Could not connect to the forecast API"
        ) from exc

    except TimeoutError as exc:
        raise ForecastError(
            "Forecast API request timed out"
        ) from exc

    except json.JSONDecodeError as exc:
        raise ForecastError(
            "Forecast API returned invalid JSON"
        ) from exc

    current = data.get("current")
    daily = data.get("daily")

    if not current:
        raise ForecastError(
            "Forecast API response does not contain current weather"
        )

    if not daily:
        raise ForecastError(
            "Forecast API response does not contain daily forecast"
        )

    return {
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
        "timezone": data.get("timezone"),
        "current": current,
        "daily": daily,
    }