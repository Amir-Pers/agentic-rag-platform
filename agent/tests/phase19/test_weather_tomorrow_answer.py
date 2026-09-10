"""
Run with:
    python -m agent.tests.phase19.test_weather_tomorrow_answer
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

    final_answer = messages[-1].content

    print("=" * 60)
    print("WEATHER TOMORROW FINAL ANSWER TEST")
    print("=" * 60)

    print(f"\nQuestion:\n{QUESTION}")
    print(f"\nFinal answer:\n{final_answer}")

    assert final_answer, "Final answer is empty."

    # The tool returns two days:
    # today:    2026-09-10
    # tomorrow: 2026-09-11
    #
    # The answer must use tomorrow's data.
    assert "2026-09-11" in final_answer or "۱۱" in final_answer, (
        "Final answer does not clearly refer to tomorrow's date."
    )

    # Today's date must not be presented as tomorrow.
    assert "۱۰ میلادی" not in final_answer, (
        "Final answer incorrectly identifies September 10 as tomorrow."
    )

    print("\nPASS")


if __name__ == "__main__":
    main()