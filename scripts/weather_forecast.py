"""
Run with:
    python -m scripts.weather_forecast
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.weather.forecast import get_forecast


# ============================================================
# Cities
# ============================================================

CITIES = {
    1: {
        "name": "تهران",
        "country": "ایران",
        "latitude": 35.6892,
        "longitude": 51.3890,
    },
    2: {
        "name": "مشهد",
        "country": "ایران",
        "latitude": 36.2972,
        "longitude": 59.6067,
    },
    3: {
        "name": "اصفهان",
        "country": "ایران",
        "latitude": 32.6546,
        "longitude": 51.6680,
    },
    4: {
        "name": "شیراز",
        "country": "ایران",
        "latitude": 29.5918,
        "longitude": 52.5837,
    },
    5: {
        "name": "تبریز",
        "country": "ایران",
        "latitude": 38.0962,
        "longitude": 46.2738,
    },
    6: {
        "name": "استانبول",
        "country": "Türkiye",
        "latitude": 41.0082,
        "longitude": 28.9784,
    },
    7: {
        "name": "باکو",
        "country": "Azerbaijan",
        "latitude": 40.4093,
        "longitude": 49.8671,
    },
}

# ============================================================
# Configuration
# ============================================================

CITY_ID = 7


# ============================================================
# Output
# ============================================================

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# ============================================================
# Functions
# ============================================================

def print_cities() -> None:
    """Print available cities."""

    print("\nAvailable cities:\n")

    for city_id, city in CITIES.items():
        print(
            f"{city_id}: "
            f"{city['name']} - {city['country']}"
        )

    print()


def get_city(city_id: int) -> dict:
    """Return city information by ID."""

    if city_id not in CITIES:
        raise ValueError(
            f"Unknown city ID: {city_id}"
        )

    return CITIES[city_id]


def save_output(city_id: int, result: dict) -> Path:
    """Save forecast result as JSON."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"weather_{city_id}.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_file


def main() -> None:
    """Fetch and print forecast for selected city."""

    city = get_city(CITY_ID)

    print_cities()

    print(
        f"Selected city: "
        f"{city['name']} - {city['country']}"
    )

    print(
        f"Coordinates: "
        f"{city['latitude']}, "
        f"{city['longitude']}"
    )

    print("\nFetching forecast...\n")

    forecast = get_forecast(
        latitude=city["latitude"],
        longitude=city["longitude"],
        forecast_days=3,
    )

    result = {
        "city_id": CITY_ID,
        "city": city,
        "forecast": forecast,
    }

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ))

    output_file = save_output(
        CITY_ID,
        result,
    )

    print(
        f"\nOutput saved to:\n"
        f"{output_file}"
    )


if __name__ == "__main__":
    main()