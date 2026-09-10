"""
Run with:
    python -m agent.tests.phase19.test_weather_tomorrow_answer
"""

from agent.agent import create_hotel_agent


QUESTION = "فردا هوای مشهد چطور است؟"

EXPECTED_TOMORROW_GREGORIAN = "2026-09-11"
EXPECTED_TOMORROW_PERSIAN = "1405/06/20"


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

    # The weather tool receives two days:
    # today:    2026-09-10
    # tomorrow: 2026-09-11
    #
    # The formatter uses fa-IR by default, so the final answer
    # should refer to tomorrow using the Persian calendar.
    assert EXPECTED_TOMORROW_PERSIAN in final_answer, (
        f"Final answer does not contain the expected Persian date: "
        f"{EXPECTED_TOMORROW_PERSIAN}"
    )

    # The Gregorian date should not be presented as the final
    # user-facing date in the Persian answer.
    assert EXPECTED_TOMORROW_GREGORIAN not in final_answer, (
        "Final answer still contains the Gregorian tomorrow date."
    )

    print("\nPASS")


if __name__ == "__main__":
    main()