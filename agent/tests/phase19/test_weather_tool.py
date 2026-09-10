"""
Run with:
    python -m agent.tests.phase19.test_weather_tool
"""
from tools.weather_tool import get_weather


def main():
    result = get_weather(
        city="مشهد",
        forecast_days=2,
    )

    print("=" * 60)
    print("WEATHER TOOL TEST")
    print("=" * 60)
    print(result)
    print("=" * 60)

    assert result.city == "مشهد"
    assert result.timezone
    assert result.current is not None
    assert result.daily is not None
    assert len(result.daily.time) == 2

    print("PASS")


if __name__ == "__main__":
    main()
