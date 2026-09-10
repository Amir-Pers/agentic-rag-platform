from __future__ import annotations

from tools.formatters.dates import format_date
from tools.schemas import WeatherResult


def format_weather(
    result: WeatherResult,
    locale: str = "fa-IR",
) -> str:
    lines = [
        "نتایج آب‌وهوا:",
        f"شهر: {result.city}",
        f"منطقه زمانی: {result.timezone}",
        "",
        "آب‌وهوای فعلی:",
        f"  دما: {result.current.temperature_2m}",
        f"  رطوبت نسبی: {result.current.relative_humidity_2m}",
        f"  سرعت باد: {result.current.wind_speed_10m}",
        "",
        "پیش‌بینی:",
    ]

    for i, date_value in enumerate(result.daily.time):
        formatted_date = format_date(
            date_value,
            locale=locale,
        )

        lines.extend(
            [
                f"  تاریخ: {formatted_date}",
                f"    حداقل دما: {result.daily.temperature_2m_min[i]}",
                f"    حداکثر دما: {result.daily.temperature_2m_max[i]}",
                f"    میزان بارش: {result.daily.precipitation_sum[i]}",
                f"    احتمال بارش: {result.daily.precipitation_probability_max[i]}",
            ]
        )

    return "\n".join(lines)