"""
Real integration test for Open-Meteo Forecast API.

Run with:
    python -m unittest tools.tests.phase17.test_forecast_integration -v
"""

import json
import unittest
from pathlib import Path

from tools.weather.forecast import get_forecast


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "forecast_tehran.json"


class ForecastIntegrationTests(unittest.TestCase):

    def test_real_forecast_api_for_tehran(self):
        latitude = 35.6892
        longitude = 51.3890

        result = get_forecast(
            latitude=latitude,
            longitude=longitude,
            forecast_days=3,
        )

        # Basic validation of the real API response
        self.assertIsInstance(result, dict)

        self.assertIn("latitude", result)
        self.assertIn("longitude", result)
        self.assertIn("timezone", result)
        self.assertIn("current", result)
        self.assertIn("daily", result)

        self.assertIsInstance(result["current"], dict)
        self.assertIsInstance(result["daily"], dict)

        self.assertIn(
            "temperature_2m",
            result["current"],
        )

        self.assertIn(
            "weather_code",
            result["current"],
        )

        self.assertIn(
            "temperature_2m_max",
            result["daily"],
        )

        self.assertIn(
            "temperature_2m_min",
            result["daily"],
        )

        # Create output directory if necessary
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save real API response
        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        # Verify output file was created
        self.assertTrue(OUTPUT_FILE.exists())
        self.assertGreater(
            OUTPUT_FILE.stat().st_size,
            0,
        )


if __name__ == "__main__":
    unittest.main()