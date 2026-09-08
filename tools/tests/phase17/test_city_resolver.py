"""
Run with:
    python -m unittest tools.tests.phase17.test_city_resolver -v
"""

import unittest
from unittest.mock import patch

from tools.weather.city_resolver import resolve_city


class CityResolverTests(unittest.TestCase):

    def test_known_city_uses_local_coordinates(self):
        latitude, longitude = resolve_city("تهران")

        self.assertEqual(latitude, 35.6892)
        self.assertEqual(longitude, 51.3890)

    def test_istanbul_uses_local_coordinates(self):
        latitude, longitude = resolve_city("استانبول")

        self.assertEqual(latitude, 41.0082)
        self.assertEqual(longitude, 28.9784)
    @patch("tools.weather.city_resolver.geocode_city")
    def test_unknown_city_uses_geocoding_fallback(self, mock_geocode):
        mock_geocode.return_value = {
            "name": "Rudehen",
            "country": "Iran",
            "country_code": "IR",
            "latitude": 35.733,
            "longitude": 51.911,
            "timezone": "Asia/Tehran",
        }

        latitude, longitude = resolve_city("رودهن")

        mock_geocode.assert_called_once_with("رودهن")

        self.assertEqual(latitude, 35.733)
        self.assertEqual(longitude, 51.911)

    def test_empty_city_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_city("")

    def test_whitespace_city_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_city("   ")


if __name__ == "__main__":
    unittest.main()