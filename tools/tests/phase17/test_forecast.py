"""
Run with:
    python -m unittest tools.tests.phase17.test_forecast -v
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from tools.weather.forecast import (
    ForecastError,
    get_forecast,
)


class ForecastTests(unittest.TestCase):

    @patch("tools.weather.forecast.urlopen")
    def test_get_forecast_returns_normalized_result(
        self,
        mock_urlopen,
    ):
        response_data = {
            "latitude": 35.6892,
            "longitude": 51.3890,
            "timezone": "Asia/Tehran",
            "current": {
                "time": "2026-09-08T19:00",
                "temperature_2m": 28.4,
                "relative_humidity_2m": 32,
                "weather_code": 1,
                "wind_speed_10m": 12.5,
            },
            "daily": {
                "time": [
                    "2026-09-08",
                    "2026-09-09",
                    "2026-09-10",
                ],
                "weather_code": [1, 2, 3],
                "temperature_2m_max": [30.2, 31.1, 29.8],
                "temperature_2m_min": [19.4, 20.1, 18.7],
                "precipitation_probability_max": [0, 10, 20],
            },
        }

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read.return_value = json.dumps(
            response_data
        ).encode("utf-8")

        mock_urlopen.return_value.__enter__.return_value = (
            mock_response
        )

        result = get_forecast(
            latitude=35.6892,
            longitude=51.3890,
            forecast_days=3,
        )

        self.assertEqual(result["latitude"], 35.6892)
        self.assertEqual(result["longitude"], 51.3890)
        self.assertEqual(
            result["timezone"],
            "Asia/Tehran",
        )

        self.assertIn("current", result)
        self.assertIn("daily", result)

        self.assertEqual(
            result["current"]["temperature_2m"],
            28.4,
        )

    def test_invalid_latitude_is_rejected(self):
        with self.assertRaises(ValueError):
            get_forecast(
                latitude=100,
                longitude=51.3890,
            )

    def test_invalid_longitude_is_rejected(self):
        with self.assertRaises(ValueError):
            get_forecast(
                latitude=35.6892,
                longitude=200,
            )

    def test_invalid_forecast_days_is_rejected(self):
        with self.assertRaises(ValueError):
            get_forecast(
                latitude=35.6892,
                longitude=51.3890,
                forecast_days=0,
            )

    def test_forecast_days_cannot_exceed_16(self):
        with self.assertRaises(ValueError):
            get_forecast(
                latitude=35.6892,
                longitude=51.3890,
                forecast_days=17,
            )

    @patch("tools.weather.forecast.urlopen")
    def test_api_failure_raises_forecast_error(
        self,
        mock_urlopen,
    ):
        mock_urlopen.side_effect = TimeoutError()

        with self.assertRaises(ForecastError):
            get_forecast(
                latitude=35.6892,
                longitude=51.3890,
            )


if __name__ == "__main__":
    unittest.main()