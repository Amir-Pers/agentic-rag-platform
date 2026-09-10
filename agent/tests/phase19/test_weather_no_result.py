"""
Run with:
    python -m agent.tests.phase19.test_weather_no_result
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.agent import create_hotel_agent


QUESTION = "آب‌وهوای شهر رودهن را بگو."

OUTPUT_DIR = Path(__file__).parent / "output"


def save_output(content: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"weather_no_result_{timestamp}.txt"

    output_file.write_text(
        content,
        encoding="utf-8",
    )

    return output_file


def main():
    lines = []

    lines.append("WEATHER NO RESULT TEST")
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

        lines.append(f"Total messages: {len(messages)}")
        lines.append("")

        for index, message in enumerate(messages, start=1):
            lines.append(f"MESSAGE {index}")
            lines.append("-" * 60)
            lines.append(f"Type: {getattr(message, 'type', 'unknown')}")
            lines.append(str(message.content))
            lines.append("")

        final_answer = str(messages[-1].content).strip()

        lines.append("FINAL ANSWER")
        lines.append("-" * 60)
        lines.append(final_answer)
        lines.append("")

        assert final_answer, "Final answer is empty."

        lines.append("CHECKS")
        lines.append("-" * 60)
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