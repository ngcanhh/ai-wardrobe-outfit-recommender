from datetime import datetime, timedelta, timezone
from dataclasses import replace
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from wardrobe.weather import (City, WeatherError, _get_json, current_weather,
                              automatic_weather, parse_current, search_cities, weather_tag)

NOW = datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc)
CITY = City(1581130, "Hanoi", 21.0245, 105.8412, "Vietnam", "Hanoi")


def payload(now=NOW):
    return {"timezone": "Asia/Ho_Chi_Minh", "current": {
        "time": int(now.timestamp()), "interval": 900, "temperature_2m": 29.0,
        "apparent_temperature": 32.0, "precipitation": 0, "weather_code": 2},
        "current_units": {"time": "unixtime", "temperature_2m": "°C", "apparent_temperature": "°C", "precipitation": "mm"}}


class WeatherTests(TestCase):
    @patch("wardrobe.weather.current_weather")
    @patch("wardrobe.weather._get_json")
    def test_automatic_location_uses_provider_coordinates_without_city_search(self, fetch, forecast):
        fetch.return_value = {"success": True, "city": "Hanoi", "latitude": 21.02, "longitude": 105.84, "country": "Vietnam", "region": "Hanoi"}
        automatic_weather()
        city = forecast.call_args.args[0]
        self.assertEqual(city.latitude, 21.02)
        self.assertEqual(city.location_source, "ipwho.is · approximate IP location")
        self.assertNotIn("ip", fetch.call_args.args[1]["fields"].split(","))
        fetch.return_value = {"success": False, "message": "rate limit"}
        with self.assertRaises(WeatherError):
            automatic_weather()

    def test_temperature_boundaries_and_wet_snow_conditions(self):
        for temperature, rain, code, expected in (
            (19.9, 0, 0, "cold"), (20, 0, 0, "mild"), (27.9, 0, 3, "mild"),
            (28, 0, 0, "hot"), (32, 0.1, 2, "rain"), (26, 0, 61, "rain"),
            (15, 0, 95, "rain"), (-2, 1, 73, "cold")):
            with self.subTest(temperature=temperature, code=code):
                self.assertEqual(weather_tag(temperature, rain, code), expected)

    def test_parse_and_expire_reading(self):
        reading = parse_current(payload(), CITY, now=NOW)
        self.assertEqual(reading.tag, "hot")
        self.assertEqual(reading.observed_at, NOW)
        self.assertEqual(reading.context()["source"], "Open-Meteo")
        self.assertEqual(reading.context()["location"], "Hanoi, Vietnam")
        self.assertTrue(reading.is_fresh(NOW + timedelta(minutes=30)))
        self.assertFalse(reading.is_fresh(NOW + timedelta(minutes=31)))

    def test_model_time_in_past_or_future_is_not_silently_used(self):
        for offset in (timedelta(hours=-4), timedelta(hours=2)):
            with self.assertRaises(WeatherError):
                parse_current(payload(NOW + offset), CITY, now=NOW)

    def test_bad_numbers_units_codes_and_timezone_are_rejected(self):
        changes = [("current", "temperature_2m", None), ("current", "apparent_temperature", float("nan")),
                   ("current", "precipitation", -1), ("current", "precipitation", True),
                   ("current", "weather_code", 999), ("current", "interval", 0),
                   ("current_units", "temperature_2m", "°F"), ("current_units", "precipitation", "inch")]
        for group, field, value in changes:
            with self.subTest(field=field, value=value), self.assertRaises(WeatherError):
                data = payload()
                data[group][field] = value
                parse_current(data, CITY, now=NOW)
        for data in ({}, {"current": None}, {**payload(), "timezone": "invalid/zone"}):
            with self.assertRaises(WeatherError):
                parse_current(data, CITY, now=NOW)

    @patch("wardrobe.weather._get_json")
    def test_geocoding_preserves_choices_and_handles_no_matches(self, fetch):
        fetch.return_value = {"results": [dict(id=CITY.id, name=CITY.name, latitude=CITY.latitude, longitude=CITY.longitude, country=CITY.country)]}
        cities = search_cities("Hanoi")
        self.assertEqual(cities[0].id, CITY.id)
        self.assertEqual(fetch.call_args.args[1]["name"], "Hanoi")
        self.assertEqual(fetch.call_args.args[1]["language"], "en")
        fetch.return_value = {}
        self.assertEqual(search_cities("Unknown city"), [])
        fetch.return_value = {"results": [{"name": "Missing ID"}]}
        with self.assertRaises(WeatherError):
            search_cities("example")

    def test_invalid_city_and_search_do_not_make_network_requests(self):
        with patch("wardrobe.weather._get_json") as fetch:
            for query in ("", "a", "x" * 101):
                with self.assertRaises(WeatherError):
                    search_cities(query)
            fetch.assert_not_called()
        for latitude, longitude in ((91, 0), (0, 181), (float("nan"), 0)):
            with self.assertRaises(WeatherError):
                City(1, "Invalid", latitude, longitude)

    @patch("wardrobe.weather._get_json")
    def test_current_request_uses_selected_city_and_explicit_units(self, fetch):
        fetch.return_value = payload(datetime.now(timezone.utc))
        reading = current_weather(CITY)
        params = fetch.call_args.args[1]
        self.assertEqual(params["latitude"], CITY.latitude)
        self.assertEqual(params["longitude"], CITY.longitude)
        self.assertEqual(params["temperature_unit"], "celsius")
        self.assertEqual(params["timeformat"], "unixtime")
        self.assertEqual(reading.city, CITY)
        current_weather(replace(CITY, timezone_name="Europe/Stockholm"))
        self.assertEqual(fetch.call_args.args[1]["timezone"], "Europe/Stockholm")

    @patch("wardrobe.weather.urlopen")
    def test_http_rate_limits_and_connection_errors(self, open_url):
        for error, expected in ((HTTPError("url", 429, "busy", {}, None), "rate limit"),
                                (URLError("offline"), "Internet"), (TimeoutError(), "Internet")):
            with self.subTest(error=error), self.assertRaisesRegex(WeatherError, expected):
                open_url.side_effect = error
                _get_json("https://api.open-meteo.com/v1/forecast", {})

    @patch("wardrobe.weather.urlopen")
    def test_bad_json_and_api_error_payload(self, open_url):
        for raw in (b"not json", b"[]", b'{"error":true}', b"x" * 1_000_001):
            response = MagicMock()
            response.read.return_value = raw
            open_url.return_value.__enter__.return_value = response
            with self.assertRaises(WeatherError):
                _get_json("https://api.open-meteo.com/v1/forecast", {})
