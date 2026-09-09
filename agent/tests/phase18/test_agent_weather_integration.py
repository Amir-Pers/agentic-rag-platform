"""
Run with:
    python -m agent.tests.phase18.test_agent_weather_integration
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "weather_agent_test.json"


def main() -> None:
    question = "امروز هوای تهران چطور است؟"

    print("=" * 70)
    print("PHASE 18 - WEATHER AGENT INTEGRATION TEST")
    print("=" * 70)
    print()
    print(f"سؤال: {question}")
    print()

    agent = create_hotel_agent()

    tool_calls = []
    final_answer = ""

    try:
        for update in agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            },
            stream_mode="updates",
        ):
            for node_data in update.values():
                if not isinstance(node_data, dict):
                    continue

                messages = node_data.get("messages", [])

                for message in messages:
                    # ثبت Tool Call
                    for tool_call in getattr(
                        message,
                        "tool_calls",
                        [],
                    ):
                        tool_calls.append(
                            {
                                "name": tool_call.get("name"),
                                "args": tool_call.get("args"),
                            }
                        )

                    # آخرین پیام متنی Agent
                    content = getattr(
                        message,
                        "content",
                        "",
                    )

                    if (
                        type(message).__name__ == "AIMessage"
                        and content
                    ):
                        final_answer = content

        weather_tool_calls = [
            call
            for call in tool_calls
            if call["name"] == "get_weather_tool"
        ]

        passed = bool(weather_tool_calls and final_answer)

        result = {
            "question": question,
            "expected_tool": "get_weather_tool",
            "tool_calls": tool_calls,
            "weather_tool_called": bool(weather_tool_calls),
            "weather_tool_call_count": len(weather_tool_calls),
            "final_answer": final_answer,
            "passed": passed,
        }

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_FILE.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        print("-" * 70)

        if weather_tool_calls:
            print("✓ Weather Tool با موفقیت توسط Agent انتخاب شد.")
            print()

            for call in weather_tool_calls:
                print(f"Tool: {call['name']}")
                print(f"Arguments: {call['args']}")
                print()
        else:
            print("✗ Agent از get_weather_tool استفاده نکرد.")
            print()

        print("-" * 70)
        print("پاسخ نهایی Agent:")
        print()
        print(final_answer or "[بدون پاسخ]")
        print()

        print("-" * 70)
        print(f"Output: {OUTPUT_FILE}")
        print()

        if passed:
            print("RESULT: PASS")
        else:
            print("RESULT: FAIL")
            raise SystemExit(1)

    except Exception as exc:
        result = {
            "question": question,
            "expected_tool": "get_weather_tool",
            "passed": False,
            "error": type(exc).__name__,
            "error_message": str(exc),
        }

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_FILE.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("-" * 70)
        print("RESULT: ERROR")
        print(f"{type(exc).__name__}: {exc}")
        print()
        print(f"Output: {OUTPUT_FILE}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
