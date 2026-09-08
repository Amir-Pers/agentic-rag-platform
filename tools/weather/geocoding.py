from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


OPEN_METEO_GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)


class GeocodingError(RuntimeError):
    """Raised when the Open-Meteo Geocoding API fails."""


def geocode_city(city: str) -> dict:
    """
    Resolve a city name to geographic information using Open-Meteo.

    Args:
        city: City name to search for.

    Returns:
        A normalized location dictionary.

    Raises:
        ValueError: If the city name is empty.
        GeocodingError: If the API request fails or no location is found.
    """

    if not city or not city.strip():
        raise ValueError("city must not be empty")

    params = {
        "name": city.strip(),
        "count": 1,
        "language": "en",
        "format": "json",
    }

    url = f"{OPEN_METEO_GEOCODING_URL}?{urlencode(params)}"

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
                raise GeocodingError(
                    f"Geocoding API returned HTTP {response.status}"
                )

            data = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as exc:
        raise GeocodingError(
            f"Geocoding API returned HTTP {exc.code}"
        ) from exc

    except URLError as exc:
        raise GeocodingError(
            "Could not connect to the geocoding API"
        ) from exc

    except TimeoutError as exc:
        raise GeocodingError(
            "Geocoding API request timed out"
        ) from exc

    except json.JSONDecodeError as exc:
        raise GeocodingError(
            "Geocoding API returned invalid JSON"
        ) from exc

    results = data.get("results")

    if not results:
        raise GeocodingError(
            f"Could not find location for city: {city}"
        )

    location = results[0]

    return {
        "name": location.get("name"),
        "country": location.get("country"),
        "country_code": location.get("country_code"),
        "latitude": location.get("latitude"),
        "longitude": location.get("longitude"),
        "timezone": location.get("timezone"),
    }