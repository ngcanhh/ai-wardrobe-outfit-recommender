"""Weather adapter with explicit city search or approved approximate IP location.

No wardrobe photos/data are sent. The IP provider sees the request's public IP;
Open-Meteo receives city coordinates. See README for attribution and limitations.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
from math import isfinite
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as URLRequest, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import certifi

TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 1_000_000
MAX_READING_AGE = timedelta(minutes=30)
MAX_MODEL_AGE = timedelta(hours=3)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain", 66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light rain showers", 81: "Moderate rain showers", 82: "Violent rain showers", 85: "Light snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}
SNOW_CODES = {71, 73, 75, 77, 85, 86}
RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}


class WeatherError(ValueError):
    """An actionable error suitable for display in the app."""


def number(value, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not low <= value <= high:
        raise WeatherError("The API returned missing or invalid data. Retry or enter the weather manually.")
    return float(value)


@dataclass(frozen=True)
class City:
    id: int
    name: str
    latitude: float
    longitude: float
    country: str = ""
    admin1: str = ""
    location_source: str = "GeoNames"
    timezone_name: str | None = None

    def __post_init__(self):
        if type(self.id) is not int or self.id <= 0 or not isinstance(self.name, str) or not self.name.strip():
            raise WeatherError("The API returned an invalid location.")
        if not isinstance(self.country, str) or not isinstance(self.admin1, str):
            raise WeatherError("The API returned an invalid location.")
        number(self.latitude, -90, 90)
        number(self.longitude, -180, 180)

    @property
    def label(self) -> str:
        return ", ".join(dict.fromkeys(part for part in (self.name, self.admin1, self.country) if part))


@dataclass(frozen=True)
class CurrentWeather:
    city: City
    temperature: float
    apparent_temperature: float
    precipitation: float
    code: int
    interval_seconds: int
    observed_at: datetime
    fetched_at: datetime
    timezone_name: str

    @property
    def tag(self) -> str:
        return weather_tag(self.apparent_temperature, self.precipitation, self.code)

    @property
    def description(self) -> str:
        return WMO[self.code]

    def is_fresh(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(timezone.utc)
        return (timedelta(0) <= now - self.fetched_at <= MAX_READING_AGE
                and -timedelta(hours=1) <= now - self.observed_at <= MAX_MODEL_AGE)

    def context(self) -> dict:
        """A persisted snapshot; historical logs never refetch the weather."""
        return {"source": "Open-Meteo", "location": self.city.label,
                "temperature_c": self.temperature, "apparent_temperature_c": self.apparent_temperature,
                "precipitation_mm": self.precipitation, "interval_seconds": self.interval_seconds,
                "weather_code": self.code, "description": self.description, "tag": self.tag,
                "observed_at": self.observed_at.isoformat(), "fetched_at": self.fetched_at.isoformat(),
                "timezone": self.timezone_name, "location_source": self.city.location_source}


def weather_tag(apparent_temperature: float, precipitation: float, code: int) -> str:
    # App-specific heuristics, not Open-Meteo's classification of clothing needs.
    if code in SNOW_CODES:
        return "cold"
    if precipitation > 0 or code in RAIN_CODES:
        return "rain"
    return "cold" if apparent_temperature < 20 else "hot" if apparent_temperature >= 28 else "mild"


def _get_json(endpoint: str, params: dict) -> dict:
    request = URLRequest(endpoint + "?" + urlencode(params), headers={"User-Agent": "AIWardrobe/0.1", "Accept": "application/json"})
    try:
        # python.org's macOS Python can lack a configured CA store. Use the
        # maintained certifi bundle while keeping certificate/hostname checks.
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(request, timeout=TIMEOUT_SECONDS, context=context) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise WeatherError("The weather response is too large. Try again later.")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("error"):
            raise WeatherError("The weather service returned an error. Retry or enter the weather manually.")
        return payload
    except HTTPError as error:
        error.close()
        if error.code == 429:
            raise WeatherError("The API rate limit was reached. Wait and retry, or enter the weather manually.") from error
        raise WeatherError(f"Could not fetch weather (HTTP {error.code}). Retry or enter the weather manually.") from error
    except (URLError, OSError, TimeoutError, HTTPException) as error:
        raise WeatherError("Could not connect to the weather API. Check your Internet connection or use manual entry.") from error
    except (ValueError, UnicodeError) as error:
        if isinstance(error, WeatherError):
            raise
        raise WeatherError("Could not read weather data from the API. Retry or use manual entry.") from error


def search_cities(query: str) -> list[City]:
    query = query.strip()
    if not 2 <= len(query) <= 100:
        raise WeatherError("City names must contain 2–100 characters.")
    payload = _get_json(GEOCODING_URL, {"name": query, "count": 5, "language": "en", "format": "json"})
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise WeatherError("The API returned an invalid location list.")
    cities = []
    try:
        for row in results:
            city = City(row["id"], row["name"], row["latitude"], row["longitude"], row.get("country", ""), row.get("admin1", ""))
            if city not in cities:
                cities.append(city)
    except (KeyError, TypeError) as error:
        raise WeatherError("The API returned incomplete location details. Try another city name.") from error
    return cities


def automatic_weather() -> CurrentWeather:
    """Approximate public-IP location of the local app server; no IP is stored.

    On a remote deployment this locates the server, not the browser. This app is
    local-only; GPS/browser location would need a separate opt-in permission.
    """
    payload = _get_json("https://ipwho.is/", {
        "fields": "success,message,city,country,region,latitude,longitude"})
    if payload.get("success") is not True:
        raise WeatherError("Could not determine the approximate IP location. Retry or select another location.")
    try:
        city = City(1, payload["city"], payload["latitude"], payload["longitude"],
                    payload.get("country", ""), payload.get("region", ""), "ipwho.is · approximate IP location")
    except (KeyError, TypeError) as error:
        raise WeatherError("The location API returned incomplete city details. Retry or select another location.") from error
    return current_weather(city)


def current_weather(city: City) -> CurrentWeather:
    payload = _get_json(FORECAST_URL, {"latitude": city.latitude, "longitude": city.longitude,
        "current": "temperature_2m,apparent_temperature,precipitation,weather_code",
        "temperature_unit": "celsius", "precipitation_unit": "mm", "timezone": city.timezone_name or "auto", "timeformat": "unixtime", "forecast_days": 1})
    return parse_current(payload, city)


def parse_current(payload: dict, city: City, now: datetime | None = None) -> CurrentWeather:
    now = now or datetime.now(timezone.utc)
    try:
        current = payload["current"]
        units = payload["current_units"]
        if (units["temperature_2m"] != "°C" or units["apparent_temperature"] != "°C"
                or units["precipitation"] != "mm" or units["time"] != "unixtime"):
            raise WeatherError("The API units do not match the requested °C/mm. This reading cannot be used for recommendations.")
        code = current["weather_code"]
        if type(code) is not int or code not in WMO:
            raise WeatherError("Unsupported weather code. Enter the weather manually.")
        interval = current["interval"]
        if type(interval) is not int or not 0 < interval <= 3600:
            raise WeatherError("Invalid API weather interval.")
        stamp = number(current["time"], 0, 32_503_680_000)
        observed = datetime.fromtimestamp(stamp, timezone.utc)
        zone_name = payload["timezone"]
        ZoneInfo(zone_name)
        reading = CurrentWeather(city, number(current["temperature_2m"], -150, 100),
            number(current["apparent_temperature"], -150, 100), number(current["precipitation"], 0, 1000),
            code, interval, observed, now, zone_name)
        if not reading.is_fresh(now):
            raise WeatherError("The API weather data is too old or has an invalid timestamp. Retry or use manual entry.")
        return reading
    except (KeyError, TypeError, OverflowError, ZoneInfoNotFoundError, ValueError) as error:
        if isinstance(error, WeatherError):
            raise
        raise WeatherError("The API returned missing or invalid weather data. Retry or use manual entry.") from error
