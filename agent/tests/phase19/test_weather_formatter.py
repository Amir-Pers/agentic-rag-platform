"""
Run with:
    python -m agent.tests.phase19.test_weather_formatter
"""
from tools.formatters.weather import format_weather
from tools.schemas import (
    WeatherCurrentResult,
    WeatherDailyResult,
    WeatherResult,
)


def main():
    result = WeatherResult(
        city="مشهد",
        latitude=36.297,
        longitude=59.606,
        timezone="Asia/Tehran",
        current=WeatherCurrentResult(
            temperature_2m=25.4,
            relative_humidity_2m=40,
            weather_code=1,
            wind_speed_10m=12.5,
        ),
        daily=WeatherDailyResult(
            time=[
                "2026-09-10",
                "2026-09-11",
            ],
            weather_code=[
                1,
                2,
            ],
            temperature_2m_max=[
                29.0,
                31.0,
            ],
            temperature_2m_min=[
                17.0,
                18.0,
            ],
            precipitation_sum=[
                0.0,
                1.2,
            ],
            precipitation_probability_max=[
                5.0,
                30.0,
            ],
        ),
    )

    output = format_weather(result)

    print("=" * 60)
    print("WEATHER FORMATTER TEST")
    print("=" * 60)
    print(output)
    print("=" * 60)

    assert "مشهد" in output
    assert "2026-09-10" in output
    assert "2026-09-11" in output
    assert "25.4" in output
    assert "29.0" in output
    assert "31.0" in output
    assert "1.2" in output
    assert "30.0" in output

    print("PASS")


if __name__ == "__main__":
    main()