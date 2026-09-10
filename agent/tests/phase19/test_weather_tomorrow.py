"""
Run with:
    python -m agent.tests.phase19.test_weather_tomorrow
"""

from agent.agent import create_hotel_agent


QUESTION = "فردا هوای مشهد چطور است؟"


def main():
    agent = create_hotel_agent()

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": QUESTION,
                }
            ]
        }
    )

    messages = result["messages"]

    weather_calls = []

    for message in messages:
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            continue

        for call in tool_calls:
            if call["name"] == "get_weather_tool":
                weather_calls.append(call)

    print("=" * 60)
    print("WEATHER TOMORROW TEST")
    print("=" * 60)

    print(f"\nQuestion:\n{QUESTION}")

    print("\nWeather tool calls:")
    print(weather_calls)

    assert weather_calls, "Weather tool was not called."

    assert len(weather_calls) == 1, (
        f"Expected exactly one weather call, "
        f"got {len(weather_calls)}"
    )

    args = weather_calls[0]["args"]

    print("\nTool arguments:")
    print(args)

    assert args["city"] == "مشهد"

    assert args["forecast_days"] == 2, (
        f"Expected forecast_days=2 for tomorrow, "
        f"got {args['forecast_days']}"
    )

    print("\nPASS")


if __name__ == "__main__":
    main()