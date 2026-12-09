"""Weather for the three supported cities, fetched and applied automatically."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import streamlit as st

from wardrobe.catalog import WEATHERS
from wardrobe.weather import City, CurrentWeather, WeatherError, current_weather

CITY_CHOICES = {
    "hanoi": City(1581130, "Hanoi", 21.0245, 105.84117, "Vietnam", location_source="Selected city", timezone_name="Asia/Ho_Chi_Minh"),
    "singapore": City(1880252, "Singapore", 1.28967, 103.85007, "Singapore", location_source="Selected city", timezone_name="Asia/Singapore"),
    "stockholm": City(2673730, "Stockholm", 59.32938, 18.06871, "Sweden", location_source="Selected city", timezone_name="Europe/Stockholm"),
}


def weather_caption(context: dict) -> str:
    zone = ZoneInfo(context["timezone"])
    observed = datetime.fromisoformat(context["observed_at"]).astimezone(zone)
    return (f"{context['source']} · {context['location']} · {context['temperature_c']:.1f} °C"
            f" (feels like {context['apparent_temperature_c']:.1f} °C) · {context['description']}"
            f" · observed {observed:%d/%m/%Y %H:%M} ({context['timezone']})")


def weather_panel(result_key: str) -> tuple[bool, CurrentWeather | None]:
    options = list(CITY_CHOICES)
    selected = st.session_state.get("selected-city", "hanoi")
    city_key = st.selectbox("City", options, index=options.index(selected),
                            format_func=lambda key: CITY_CHOICES[key].name, key="weather-city-option")
    st.session_state["selected-city"] = city_key
    manual = st.checkbox("Enter weather manually", value=st.session_state.get("manual-weather-preference", False), key="weather-manual")
    st.session_state["manual-weather-preference"] = manual
    if manual:
        return False, None
    city = CITY_CHOICES[city_key]
    readings = st.session_state.setdefault("city-weather-readings", {})
    attempts = st.session_state.setdefault("city-weather-attempts", {})
    errors = st.session_state.setdefault("city-weather-errors", {})
    reading = readings.get(city_key)
    now = datetime.now(timezone.utc)
    refresh = st.button("Refresh weather")
    due = reading is None or not reading.is_fresh(now)
    retry_due = city_key not in attempts or now - attempts[city_key] >= timedelta(minutes=5)
    if refresh or due and retry_due:
        attempts[city_key] = now
        readings.pop(city_key, None)
        errors.pop(city_key, None)
        st.session_state.pop(result_key, None)
        reading = None
        try:
            with st.spinner(f"Fetching weather for {city.name}…"):
                reading = current_weather(city)
            readings[city_key] = reading
        except WeatherError as error:
            errors[city_key] = str(error)
    if reading and reading.is_fresh():
        st.info(weather_caption(reading.context()))
        st.caption(f"Automatically applying the {WEATHERS[reading.tag]} tag to recommendations · current conditions, not an all-day forecast.")
    else:
        reading = None
        st.warning(errors.get(city_key, "Weather data has expired. Refresh it or use manual entry."))
    st.caption("Source: [Open-Meteo](https://open-meteo.com/). Only the selected city coordinates are sent; no GPS or IP lookup. Readings are reused for up to 30 minutes.")
    return True, reading
