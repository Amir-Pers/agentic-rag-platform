"""
Run with:
    python -m agent.tests.phase19.test_rag_no_result
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.agent import create_hotel_agent


QUESTION = "شرایط لغو رزرو هتل پرشین پلازا چیست؟"

EXPECTED_NO_RESULT = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."
)

OUTPUT_DIR = Path(__file__).parent / "output"


def save_output(content: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"rag_no_result_{timestamp}.txt"

    output_file.write_text(
        content,
        encoding="utf-8",
    )

    return output_file


def main():
    lines = []

    lines.append("RAG NO RESULT TEST")
    lines.append("=" * 60)
    lines.append(f"Question:\n{QUESTION}")
    lines.append("")

    try:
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

        lines.append(f"Tool messages found: {len(tool_messages)}")
        lines.append("")

        for index, message in enumerate(tool_messages, start=1):
            lines.append(f"TOOL MESSAGE {index}")
            lines.append("-" * 60)
            lines.append(str(message.content))
            lines.append("")

        final_answer = str(messages[-1].content).strip()

        lines.append("FINAL ANSWER")
        lines.append("-" * 60)
        lines.append(final_answer)
        lines.append("")

        assert tool_messages, "No tool message found."

        tool_result = "\n".join(
            str(message.content)
            for message in tool_messages
        )

        assert EXPECTED_NO_RESULT in tool_result, (
            "RAG did not return the expected no-result message."
        )

        assert final_answer, "Final answer is empty."

        lines.append("CHECKS")
        lines.append("-" * 60)
        lines.append("RAG no-result message: PASS")
        lines.append("Final answer is not empty: PASS")
        lines.append("")

        lines.append("RESULT")
        lines.append("-" * 60)
        lines.append("PASS")

    except Exception as exc:
        lines.append("RESULT")
        lines.append("-" * 60)
        lines.append("FAIL")
        lines.append("")
        lines.append("ERROR")
        lines.append("-" * 60)
        lines.append(f"{type(exc).__name__}: {exc}")

    save_output("\n".join(lines))


if __name__ == "__main__":
    main()