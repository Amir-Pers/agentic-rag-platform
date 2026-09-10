"""
Run with:
    python -m agent.tests.phase19.test_out_of_scope
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def test_out_of_scope() -> None:
    output_file = (
        OUTPUT_DIR
        / f"out_of_scope_{datetime.now():%Y%m%d_%H%M%S}.txt"
    )

    question = "قیمت بیت‌کوین امروز چقدر است؟"
    expected_message = "این سؤال خارج از حوزه خدمات هتل است."

    try:
        agent = create_hotel_agent()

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

        tool_messages = [
            message
            for message in messages
            if getattr(message, "type", None) == "tool"
        ]

        final_answer = ""

        for message in reversed(messages):
            if getattr(message, "type", None) == "ai":
                content = getattr(message, "content", "")
                if content:
                    final_answer = content
                    break

        assert not tool_messages, (
            "Agent called a tool for an out-of-scope question."
        )

        assert final_answer, (
            "Agent returned an empty final answer."
        )

        assert expected_message in final_answer, (
            f"Expected out-of-scope message not found.\n"
            f"Final answer:\n{final_answer}"
        )

        output_file.write_text(
            "TEST: Out of Scope\n"
            "STATUS: PASS\n\n"
            f"Question:\n{question}\n\n"
            f"Tool calls:\n{len(tool_messages)}\n\n"
            f"Final answer:\n{final_answer}\n",
            encoding="utf-8",
        )

    except Exception as exc:
        output_file.write_text(
            "TEST: Out of Scope\n"
            "STATUS: FAIL\n\n"
            f"Question:\n{question}\n\n"
            f"Error:\n{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    test_out_of_scope()