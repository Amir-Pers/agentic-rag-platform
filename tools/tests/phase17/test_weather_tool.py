"""
Run with:
    python -m unittest tools.tests.phase17.test_weather_tool -v
"""
import unittest
from unittest.mock import patch

from tools.weather_tool import get_weather


class WeatherToolTests(unittest.TestCase):

    @patch("tools.weather_tool.get_forecast")
    @patch("tools.weather_tool.resolve_city")
    def test_get_weather_returns_normalized_result(
        self,
        mock_resolve_city,
        mock_get_forecast,
    ):
        mock_resolve_city.return_value = (35.6892, 51.3890)

        mock_get_forecast.return_value = {
            "latitude": 35.6875,
            "longitude": 51.375,
            "timezone": "Asia/Tehran",
            "current": {
                "temperature_2m": 23.3,
                "relative_humidity_2m": 50,
                "weather_code": 3,
                "wind_speed_10m": 21.6,
            },
            "daily": {
                "time": [
                    "2026-09-08",
                    "2026-09-09",
                    "2026-09-10",
                ],
                "weather_code": [3, 2, 3],
                "temperature_2m_max": [33.3, 31.7, 32.6],
                "temperature_2m_min": [22.3, 20.7, 21.1],
                "precipitation_probability_max": [58, 0, 3],
            },
        }

        result = get_weather("تهران")

        self.assertEqual(result["city"], "تهران")
        self.assertEqual(result["latitude"], 35.6875)
        self.assertEqual(result["longitude"], 51.375)
        self.assertEqual(result["timezone"], "Asia/Tehran")

        self.assertIn("current", result)
        self.assertIn("daily", result)

        mock_resolve_city.assert_called_once_with("تهران")
        mock_get_forecast.assert_called_once_with(
            latitude=35.6892,
            longitude=51.3890,
            forecast_days=3,
        )

    @patch("tools.weather_tool.resolve_city")
    def test_empty_city_is_rejected(self, mock_resolve_city):
        with self.assertRaises(ValueError):
            get_weather("")

        mock_resolve_city.assert_not_called()

    @patch("tools.weather_tool.resolve_city")
    def test_whitespace_city_is_rejected(self, mock_resolve_city):
        with self.assertRaises(ValueError):
            get_weather("   ")

        mock_resolve_city.assert_not_called()

    @patch("tools.weather_tool.get_forecast")
    @patch("tools.weather_tool.resolve_city")
    def test_city_name_is_stripped(
        self,
        mock_resolve_city,
        mock_get_forecast,
    ):
        mock_resolve_city.return_value = (35.6892, 51.3890)

        mock_get_forecast.return_value = {
            "latitude": 35.6875,
            "longitude": 51.375,
            "timezone": "Asia/Tehran",
            "current": {},
            "daily": {},
        }

        result = get_weather("  تهران  ")

        self.assertEqual(result["city"], "تهران")
        mock_resolve_city.assert_called_once_with("تهران")

    @patch("tools.weather_tool.get_forecast")
    @patch("tools.weather_tool.resolve_city")
    def test_custom_forecast_days(
        self,
        mock_resolve_city,
        mock_get_forecast,
    ):
        mock_resolve_city.return_value = (41.0082, 28.9784)

        mock_get_forecast.return_value = {
            "latitude": 41.0,
            "longitude": 29.0,
            "timezone": "Europe/Istanbul",
            "current": {},
            "daily": {},
        }

        result = get_weather(
            city="استانبول",
            forecast_days=7,
        )

        self.assertEqual(result["city"], "استانبول")

        mock_get_forecast.assert_called_once_with(
            latitude=41.0082,
            longitude=28.9784,
            forecast_days=7,
        )


if __name__ == "__main__":
    unittest.main()