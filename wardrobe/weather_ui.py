"""Weather for the three supported cities, fetched and applied automatically."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import streamlit as st

from wardrobe.catalog import WEATHERS
from wardrobe.weather import City, CurrentWeather, WeatherError, current_weather

CITY_CHOICES = {
    "hanoi": City(1581130, "Hà Nội", 21.0245, 105.84117, "Việt Nam", location_source="Thành phố đã chọn", timezone_name="Asia/Ho_Chi_Minh"),
    "singapore": City(1880252, "Singapore", 1.28967, 103.85007, "Singapore", location_source="Thành phố đã chọn", timezone_name="Asia/Singapore"),
    "stockholm": City(2673730, "Stockholm", 59.32938, 18.06871, "Thụy Điển", location_source="Thành phố đã chọn", timezone_name="Europe/Stockholm"),
}


def weather_caption(context: dict) -> str:
    zone = ZoneInfo(context["timezone"])
    observed = datetime.fromisoformat(context["observed_at"]).astimezone(zone)
    return (f"{context['source']} · {context['location']} · {context['temperature_c']:.1f} °C"
            f" (cảm nhận {context['apparent_temperature_c']:.1f} °C) · {context['description']}"
            f" · dữ liệu {observed:%d/%m/%Y %H:%M} ({context['timezone']})")


def weather_panel(result_key: str) -> tuple[bool, CurrentWeather | None]:
    options = list(CITY_CHOICES)
    selected = st.session_state.get("selected-city", "hanoi")
    city_key = st.selectbox("Thành phố", options, index=options.index(selected),
                            format_func=lambda key: CITY_CHOICES[key].name, key="weather-city-option")
    st.session_state["selected-city"] = city_key
    manual = st.checkbox("Nhập thời tiết bằng tay khi cần", value=st.session_state.get("manual-weather-preference", False), key="weather-manual")
    st.session_state["manual-weather-preference"] = manual
    if manual:
        return False, None
    city = CITY_CHOICES[city_key]
    readings = st.session_state.setdefault("city-weather-readings", {})
    attempts = st.session_state.setdefault("city-weather-attempts", {})
    errors = st.session_state.setdefault("city-weather-errors", {})
    reading = readings.get(city_key)
    now = datetime.now(timezone.utc)
    refresh = st.button("Cập nhật thời tiết")
    due = reading is None or not reading.is_fresh(now)
    retry_due = city_key not in attempts or now - attempts[city_key] >= timedelta(minutes=5)
    if refresh or due and retry_due:
        attempts[city_key] = now
        readings.pop(city_key, None)
        errors.pop(city_key, None)
        st.session_state.pop(result_key, None)
        reading = None
        try:
            with st.spinner(f"Đang lấy thời tiết {city.name}…"):
                reading = current_weather(city)
            readings[city_key] = reading
        except WeatherError as error:
            errors[city_key] = str(error)
    if reading and reading.is_fresh():
        st.info(weather_caption(reading.context()))
        st.caption(f"Tự áp dụng nhãn {WEATHERS[reading.tag]} khi phối đồ · dữ liệu hiện tại, không phải dự báo cả ngày.")
    else:
        reading = None
        st.warning(errors.get(city_key, "Dữ liệu thời tiết đã hết hạn. Bấm cập nhật hoặc chọn nhập tay."))
    st.caption("Nguồn: [Open-Meteo](https://open-meteo.com/). Không lấy GPS/IP; chỉ gửi tọa độ của thành phố đã chọn. Dùng lại dữ liệu tối đa 30 phút.")
    return True, reading
