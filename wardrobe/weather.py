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
    0: "Quang đãng", 1: "Ít mây", 2: "Có mây", 3: "Nhiều mây", 45: "Sương mù", 48: "Sương mù đóng băng",
    51: "Mưa phùn nhẹ", 53: "Mưa phùn", 55: "Mưa phùn dày", 56: "Mưa phùn đóng băng nhẹ", 57: "Mưa phùn đóng băng",
    61: "Mưa nhẹ", 63: "Mưa vừa", 65: "Mưa lớn", 66: "Mưa đóng băng nhẹ", 67: "Mưa đóng băng",
    71: "Tuyết nhẹ", 73: "Tuyết vừa", 75: "Tuyết dày", 77: "Tuyết hạt",
    80: "Mưa rào nhẹ", 81: "Mưa rào", 82: "Mưa rào lớn", 85: "Tuyết rào nhẹ", 86: "Tuyết rào lớn",
    95: "Dông", 96: "Dông kèm mưa đá nhẹ", 99: "Dông kèm mưa đá lớn",
}
SNOW_CODES = {71, 73, 75, 77, 85, 86}
RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}


class WeatherError(ValueError):
    """An actionable error suitable for display in the app."""


def number(value, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not low <= value <= high:
        raise WeatherError("API trả dữ liệu thiếu hoặc không hợp lệ. Hãy thử lại hoặc nhập thời tiết bằng tay.")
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
            raise WeatherError("API trả địa điểm không hợp lệ.")
        if not isinstance(self.country, str) or not isinstance(self.admin1, str):
            raise WeatherError("API trả địa điểm không hợp lệ.")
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
            raise WeatherError("Phản hồi thời tiết quá lớn. Hãy thử lại sau.")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("error"):
            raise WeatherError("Dịch vụ thời tiết trả lỗi. Hãy thử lại hoặc dùng nhập tay.")
        return payload
    except HTTPError as error:
        error.close()
        if error.code == 429:
            raise WeatherError("API đang giới hạn lượt gọi. Hãy đợi rồi thử lại, hoặc nhập thời tiết bằng tay.") from error
        raise WeatherError(f"Không lấy được thời tiết (HTTP {error.code}). Hãy thử lại hoặc nhập tay.") from error
    except (URLError, OSError, TimeoutError, HTTPException) as error:
        raise WeatherError("Không kết nối được API thời tiết. Kiểm tra Internet hoặc chuyển sang nhập tay.") from error
    except (ValueError, UnicodeError) as error:
        if isinstance(error, WeatherError):
            raise
        raise WeatherError("Không đọc được dữ liệu thời tiết từ API. Hãy thử lại hoặc nhập tay.") from error


def search_cities(query: str) -> list[City]:
    query = query.strip()
    if not 2 <= len(query) <= 100:
        raise WeatherError("Tên thành phố cần từ 2 đến 100 ký tự.")
    payload = _get_json(GEOCODING_URL, {"name": query, "count": 5, "language": "vi", "format": "json"})
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise WeatherError("API trả danh sách địa điểm không hợp lệ.")
    cities = []
    try:
        for row in results:
            city = City(row["id"], row["name"], row["latitude"], row["longitude"], row.get("country", ""), row.get("admin1", ""))
            if city not in cities:
                cities.append(city)
    except (KeyError, TypeError) as error:
        raise WeatherError("API trả địa điểm thiếu thông tin. Hãy tìm lại bằng tên thành phố khác.") from error
    return cities


def automatic_weather() -> CurrentWeather:
    """Approximate public-IP location of the local app server; no IP is stored.

    On a remote deployment this locates the server, not the browser. This app is
    local-only; GPS/browser location would need a separate opt-in permission.
    """
    payload = _get_json("https://ipwho.is/", {
        "fields": "success,message,city,country,region,latitude,longitude"})
    if payload.get("success") is not True:
        raise WeatherError("Chưa xác định được vị trí từ IP. Có thể thử lại hoặc chọn địa điểm khác.")
    try:
        city = City(1, payload["city"], payload["latitude"], payload["longitude"],
                    payload.get("country", ""), payload.get("region", ""), "ipwho.is · IP gần đúng")
    except (KeyError, TypeError) as error:
        raise WeatherError("API vị trí thiếu thông tin thành phố. Hãy thử lại hoặc chọn địa điểm khác.") from error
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
            raise WeatherError("Đơn vị API khác với °C/mm yêu cầu; chưa dùng dữ liệu này để gợi ý.")
        code = current["weather_code"]
        if type(code) is not int or code not in WMO:
            raise WeatherError("Mã thời tiết chưa được hỗ trợ. Hãy nhập thời tiết bằng tay.")
        interval = current["interval"]
        if type(interval) is not int or not 0 < interval <= 3600:
            raise WeatherError("Khoảng thời gian dữ liệu API không hợp lệ.")
        stamp = number(current["time"], 0, 32_503_680_000)
        observed = datetime.fromtimestamp(stamp, timezone.utc)
        zone_name = payload["timezone"]
        ZoneInfo(zone_name)
        reading = CurrentWeather(city, number(current["temperature_2m"], -150, 100),
            number(current["apparent_temperature"], -150, 100), number(current["precipitation"], 0, 1000),
            code, interval, observed, now, zone_name)
        if not reading.is_fresh(now):
            raise WeatherError("Dữ liệu thời tiết API đã quá cũ hoặc thời điểm không hợp lệ. Hãy thử lại hoặc nhập tay.")
        return reading
    except (KeyError, TypeError, OverflowError, ZoneInfoNotFoundError, ValueError) as error:
        if isinstance(error, WeatherError):
            raise
        raise WeatherError("API trả dữ liệu thời tiết thiếu hoặc không hợp lệ. Hãy thử lại hoặc nhập tay.") from error
