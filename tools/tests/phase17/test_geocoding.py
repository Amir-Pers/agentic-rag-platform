"""
Run with:
    python -m unittest tools.tests.phase17.test_geocoding -v
"""

import unittest

from tools.weather.geocoding import (
    GeocodingError,
    geocode_city,
)


class GeocodingTests(unittest.TestCase):

    def test_geocode_tehran(self):
        result = geocode_city("Tehran")

        self.assertIsInstance(result, dict)

        self.assertEqual(result["name"], "Tehran")
        self.assertEqual(result["country"], "Iran")

        self.assertIsInstance(result["latitude"], float)
        self.assertIsInstance(result["longitude"], float)

        self.assertIsNotNone(result["timezone"])

    def test_geocode_istanbul(self):
        result = geocode_city("Istanbul")

        self.assertIsInstance(result, dict)

        self.assertEqual(result["name"], "Istanbul")
        self.assertEqual(result["country"], "Türkiye")

        self.assertIsInstance(result["latitude"], float)
        self.assertIsInstance(result["longitude"], float)

    def test_empty_city_is_rejected(self):
        with self.assertRaises(ValueError):
            geocode_city("")

    def test_whitespace_city_is_rejected(self):
        with self.assertRaises(ValueError):
            geocode_city("   ")

    def test_unknown_city_raises_error(self):
        with self.assertRaises(GeocodingError):
            geocode_city(
                "ThisCityDefinitelyDoesNotExist123456789"
            )


if __name__ == "__main__":
    unittest.main()