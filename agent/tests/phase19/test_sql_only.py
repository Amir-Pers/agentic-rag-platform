"""
Run with:
    python -m agent.tests.phase19.test_sql_only
"""

from __future__ import annotations

from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "sql_only.txt"


def main() -> None:
    question = "چه هتل‌هایی در تهران داریم؟"

    agent = create_hotel_agent()

    tool_calls = []
    final_answer = ""
    error = None

    try:
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            }
        )

        messages = result.get("messages", [])

        for message in messages:
            for tool_call in getattr(message, "tool_calls", []) or []:
                tool_calls.append(
                    {
                        "name": tool_call["name"],
                        "args": tool_call["args"],
                    }
                )

        for message in reversed(messages):
            content = getattr(message, "content", None)

            if isinstance(content, str) and content.strip():
                final_answer = content.strip()
                break

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    tool_names = [call["name"] for call in tool_calls]
    expected_tools = {
        "search_hotels",
        "search_rooms",
        "check_room_availability",
        "get_customer_bookings",
        "get_booking",
    }

    passed = (
        error is None
        and bool(final_answer)
        and len(tool_names) > 0
        and all(
            name in expected_tools
            for name in tool_names
        )
    )

    output = f"""
PHASE 19 — SQL-ONLY TEST
========================

Question:
{question}

Expected behavior:
- Use SQL tool(s) only.
- Do not use RAG.
- Do not use Weather.

Tool calls:
{tool_calls}

Tool names:
{tool_names}

Final answer:
{final_answer}

Error:
{error}

Result:
{"PASS" if passed else "FAIL"}
""".strip()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(output, encoding="utf-8")

    print(output)

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()