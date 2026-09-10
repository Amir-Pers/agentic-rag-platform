"""
Run with:
    python -m agent.tests.phase19.test_rag_weather
"""

from __future__ import annotations

from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "rag_weather.txt"

EXPECTED_RAG_TOOLS = {
    "search_hotel_knowledge_tool",
}

EXPECTED_WEATHER_TOOLS = {
    "get_weather_tool",
}

EXPECTED_SQL_TOOLS = {
    "search_hotels",
    "search_rooms",
    "check_room_availability",
    "get_customer_bookings",
    "get_booking",
}


def main() -> None:
    question = (
        "قوانین کنسلی هتل قصر طلایی چیست "
        "و امروز هوای مشهد چطور است؟"
    )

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
            if getattr(message, "tool_calls", None):
                for call in message.tool_calls:
                    tool_calls.append(
                        {
                            "name": call["name"],
                            "args": call.get("args", {}),
                        }
                    )

        if messages:
            final_answer = messages[-1].content

    except Exception as exc:
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }

    tool_names = [
        call["name"]
        for call in tool_calls
    ]

    has_rag = any(
        name in EXPECTED_RAG_TOOLS
        for name in tool_names
    )

    has_weather = any(
        name in EXPECTED_WEATHER_TOOLS
        for name in tool_names
    )

    has_sql = any(
        name in EXPECTED_SQL_TOOLS
        for name in tool_names
    )

    passed = (
        error is None
        and bool(final_answer)
        and has_rag
        and has_weather
        and not has_sql
    )

    output = f"""
PHASE 19 — RAG + WEATHER TEST
=============================

Question:
{question}

Expected behavior:
- Use the RAG tool.
- Use the Weather tool.
- Do not use SQL.
- Produce a final answer.

Tool calls:
{tool_calls}

Tool names:
{tool_names}

RAG tool used:
{has_rag}

Weather tool used:
{has_weather}

SQL tool used:
{has_sql}

Final answer:
{final_answer}

Error:
{error}

Result:
{"PASS" if passed else "FAIL"}
""".strip()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        output,
        encoding="utf-8",
    )

    print(output)


if __name__ == "__main__":
    main()