"""
Run with:
    python -m agent.tests.phase19.test_sql_no_result
"""
from __future__ import annotations

from agent.agent import create_hotel_agent


QUESTION = "هتل‌های شهر رودهن را پیدا کن."
EXPECTED_NO_RESULT = "هیچ نتیجه‌ای پیدا نشد."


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

    tool_messages = [
        message
        for message in messages
        if getattr(message, "type", "") == "tool"
    ]

    assert tool_messages, "No tool message found."

    assert any(
        EXPECTED_NO_RESULT in str(message.content)
        for message in tool_messages
    ), "SQL tool did not return the expected no-result message."

    final_answer = str(messages[-1].content).strip()

    assert final_answer, "Final answer is empty."

    print("SQL NO RESULT TEST")
    print("=" * 50)
    print(f"Question:\n{QUESTION}")
    print()
    print(f"Final answer:\n{final_answer}")
    print()
    print("Tool no-result message: PASS")
    print("Final answer is not empty: PASS")
    print()
    print("PASS")


if __name__ == "__main__":
    main()