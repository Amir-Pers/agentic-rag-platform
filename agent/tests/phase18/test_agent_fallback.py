"""
Run with:
    python -m agent.tests.phase18.test_agent_fallback
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "agent_fallback_test.json"

EXPECTED_FALLBACK = (
    "اطلاعات کافی برای پاسخ به این سؤال در اطلاعات موجود نیست."
)


def main() -> None:
    question = "آلبرت اینشتین در چه سالی متولد شد؟"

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
                for tool_call in message.tool_calls:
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
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }

    passed = (
        error is None
        and bool(final_answer)
        and EXPECTED_FALLBACK in final_answer
        and len(tool_calls) == 0
    )

    result = {
        "question": question,
        "expected_fallback": EXPECTED_FALLBACK,
        "tool_calls": tool_calls,
        "tool_call_count": len(tool_calls),
        "final_answer": final_answer,
        "error": error,
        "passed": passed,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()