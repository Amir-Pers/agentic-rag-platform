from __future__ import annotations

from langchain_core.tools import tool

from tools.formatters.weather import format_weather
from tools.weather.forecast import ForecastError
from tools.weather.geocoding import GeocodingError
from tools.weather_tool import get_weather


@tool
def get_weather_tool(
    city: str,
    forecast_days: int = 3,
) -> str:
    """Get the current weather and forecast for a city.

    Use this tool when the user asks about:
    - current weather
    - temperature
    - weather forecast
    - rain
    - wind
    - weather conditions

    Forecast day rules:
    - For "today", use forecast_days=1.
    - For "tomorrow", use forecast_days=2.
    - For multiple future days, use the number of days needed,
      up to the supported maximum.
    - Do not use forecast_days=1 for "tomorrow".

    Do not use this tool for hotel information,
    hotel policies, room prices, bookings, or room availability.
    """
    
    try:
        result = get_weather(
            city=city,
            forecast_days=forecast_days,
        )

        return format_weather(result)

    except GeocodingError:
        return (
            "خطا در دریافت اطلاعات آب‌وهوا: "
            f"موقعیت «{city}» پیدا نشد."
        )

    except ForecastError:
        return (
            "خطا در دریافت اطلاعات آب‌وهوا: "
            "سرویس پیش‌بینی آب‌وهوا در دسترس نیست."
        )


WEATHER_TOOLS = [
    get_weather_tool,
]