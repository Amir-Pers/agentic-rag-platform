"""
Run with:
    python -m agent.tests.phase19.test_booking_dates_answer
"""

from agent.agent import create_hotel_agent


QUESTION = (
    "برای رزرو شماره 2، هر سه مورد زیر را بگو: "
    "تاریخ ثبت رزرو، تاریخ ورود و تاریخ خروج."
)

EXPECTED_BOOKING_DATE = "1405/06/10"
EXPECTED_CHECK_IN = "1405/06/14"
EXPECTED_CHECK_OUT = "1405/06/19"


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
    print("BOOKING DATE FINAL ANSWER TEST")
    print("=" * 60)

    print(f"\nQuestion:\n{QUESTION}")
    print(f"\nFinal answer:\n{final_answer}")

    assert final_answer, "Final answer is empty."

    # The answer must contain the correct Persian dates.
    assert EXPECTED_BOOKING_DATE in final_answer, (
        f"Booking date {EXPECTED_BOOKING_DATE} "
        "was not found in the final answer."
    )

    assert EXPECTED_CHECK_IN in final_answer, (
        f"Check-in date {EXPECTED_CHECK_IN} "
        "was not found in the final answer."
    )

    assert EXPECTED_CHECK_OUT in final_answer, (
        f"Check-out date {EXPECTED_CHECK_OUT} "
        "was not found in the final answer."
    )

    # Gregorian dates should not appear in the final Persian answer.
    assert "2026-09-01" not in final_answer, (
        "Gregorian booking date found in final answer."
    )

    assert "2026-09-05" not in final_answer, (
        "Gregorian check-in date found in final answer."
    )

    assert "2026-09-10" not in final_answer, (
        "Gregorian check-out date found in final answer."
    )

    print("\nPASS")


if __name__ == "__main__":
    main()
