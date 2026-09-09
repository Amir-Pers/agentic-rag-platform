from __future__ import annotations

from langchain_core.tools import tool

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

    Do not use this tool for hotel information,
    hotel policies, room prices, bookings, or room availability.
    """
    result = get_weather(
        city=city,
        forecast_days=forecast_days,
    )

    return _format_weather_result(result)


def _format_weather_result(result: dict) -> str:
    current = result["current"]
    daily = result["daily"]

    lines = [
        f"City: {result['city']}",
        f"Timezone: {result['timezone']}",
        "",
        "Current weather:",
        f"- Temperature: {current['temperature_2m']}",
        f"- Relative humidity: {current['relative_humidity_2m']}",
        f"- Wind speed: {current['wind_speed_10m']}",
        "",
        "Forecast:",
    ]

    for i, date in enumerate(daily["time"]):
        lines.append(
            f"- {date}: "
            f"min={daily['temperature_2m_min'][i]}, "
            f"max={daily['temperature_2m_max'][i]}, "
            f"precipitation={daily['precipitation_sum'][i]}"
        )

    return "\n".join(lines)


WEATHER_TOOLS = [
    get_weather_tool,
]