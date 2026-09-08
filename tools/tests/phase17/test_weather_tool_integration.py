"""
Real integration test for the Weather Tool.

This test calls the real Open-Meteo Forecast API.

Run with:
    python -m unittest tools.tests.phase17.test_weather_tool_integration -v
"""

import json
import unittest
from pathlib import Path

from tools.weather_tool import get_weather


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "weather_tool_tehran.json"


class WeatherToolIntegrationTests(unittest.TestCase):

    def test_real_weather_tool_for_tehran(self):
        result = get_weather(
            city="تهران",
            forecast_days=3,
        )

        # Top-level structure
        self.assertIsInstance(result, dict)
        self.assertEqual(result["city"], "تهران")

        self.assertIn("latitude", result)
        self.assertIn("longitude", result)
        self.assertIn("timezone", result)
        self.assertIn("current", result)
        self.assertIn("daily", result)

        # Coordinates
        self.assertIsInstance(result["latitude"], (int, float))
        self.assertIsInstance(result["longitude"], (int, float))

        self.assertGreaterEqual(result["latitude"], -90)
        self.assertLessEqual(result["latitude"], 90)

        self.assertGreaterEqual(result["longitude"], -180)
        self.assertLessEqual(result["longitude"], 180)

        # Current weather
        current = result["current"]

        self.assertIsInstance(current, dict)
        self.assertIn("temperature_2m", current)
        self.assertIn("relative_humidity_2m", current)
        self.assertIn("weather_code", current)
        self.assertIn("wind_speed_10m", current)

        # Daily forecast
        daily = result["daily"]

        self.assertIsInstance(daily, dict)
        self.assertIn("time", daily)
        self.assertIn("weather_code", daily)
        self.assertIn("temperature_2m_max", daily)
        self.assertIn("temperature_2m_min", daily)
        self.assertIn("precipitation_probability_max", daily)

        self.assertEqual(len(daily["time"]), 3)
        self.assertEqual(len(daily["weather_code"]), 3)
        self.assertEqual(len(daily["temperature_2m_max"]), 3)
        self.assertEqual(len(daily["temperature_2m_min"]), 3)

        # Save real response for inspection
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with OUTPUT_FILE.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        self.assertTrue(OUTPUT_FILE.exists())
        self.assertGreater(
            OUTPUT_FILE.stat().st_size,
            0,
        )


if __name__ == "__main__":
    unittest.main()