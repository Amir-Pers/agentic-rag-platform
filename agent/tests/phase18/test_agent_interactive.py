"""
Run with:
    python -m agent.tests.phase18.test_agent_interactive
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.agent import create_hotel_agent


# ============================================================
# QUESTION
# ============================================================

QUESTION_EXAMPLE = {
    1:"رزروهای زهرا احمدی را به من نشان بده.",
    2:"هتل‌های ۵ ستاره تهران را معرفی کن.",
    3:"در تهران اتاقی برای ۳ نفر با قیمت کمتر از ۲۰۰ پیدا کن.",
    4:"در تهران اتاقی با ظرفیت منفی ۲- نفر پیدا کن.",
    5:"در تهران اتاقی با حداکثر قیمت منفی ۵۰- پیدا کن.",
}


QUESTION = QUESTION_EXAMPLE[5]
# QUESTION = "هتل 7 ستاره خوب چی پیشنهاد میدی؟"


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "interactive_agent_result.txt"


# ============================================================
# EXTRACTORS
# ============================================================

def extract_tool_calls(messages: list) -> list[dict]:
    tool_calls = []

    for message in messages:
        calls = getattr(message, "tool_calls", None)

        if not calls:
            continue

        for call in calls:
            tool_calls.append(
                {
                    "tool": call.get("name"),
                    "arguments": call.get("args"),
                }
            )

    return tool_calls


def extract_tool_results(messages: list) -> list[dict]:
    results = []

    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue

        results.append(
            {
                "tool": getattr(message, "name", None),
                "content": str(getattr(message, "content", "")),
            }
        )

    return results


def extract_final_answer(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) != "ai":
            continue

        content = getattr(message, "content", "")

        if content:
            return str(content)

    return ""


# ============================================================
# REPORT
# ============================================================

def format_report(
    question: str,
    messages: list,
    elapsed_seconds: float,
) -> str:

    tool_calls = extract_tool_calls(messages)
    tool_results = extract_tool_results(messages)
    final_answer = extract_final_answer(messages)

    lines: list[str] = []

    lines.append("=" * 80)
    lines.append("HOTEL AGENT INTERACTIVE TEST")
    lines.append("=" * 80)

    lines.append("")
    lines.append(
        f"Generated at: "
        f"{datetime.now().isoformat(timespec='seconds')}"
    )

    lines.append(f"Execution time: {elapsed_seconds:.2f} seconds")

    # --------------------------------------------------------
    # QUESTION
    # --------------------------------------------------------

    lines.append("")
    lines.append("-" * 80)
    lines.append("USER QUESTION")
    lines.append("-" * 80)
    lines.append(question)

    # --------------------------------------------------------
    # TOOL CALLS
    # --------------------------------------------------------

    lines.append("")
    lines.append("-" * 80)
    lines.append("TOOL CALLS")
    lines.append("-" * 80)

    if not tool_calls:
        lines.append("No tool was used.")
    else:
        for index, call in enumerate(tool_calls, start=1):
            lines.append(f"[Tool Call {index}]")
            lines.append(f"Tool: {call['tool']}")
            lines.append(f"Arguments: {call['arguments']}")
            lines.append("")

    # --------------------------------------------------------
    # TOOL RESULTS
    # --------------------------------------------------------

    lines.append("")
    lines.append("-" * 80)
    lines.append("TOOL RESULTS")
    lines.append("-" * 80)

    if not tool_results:
        lines.append("No tool result.")
    else:
        for index, result in enumerate(tool_results, start=1):
            lines.append(f"[Tool Result {index}]")
            lines.append(f"Tool: {result['tool']}")
            lines.append("")
            lines.append(result["content"])
            lines.append("")

    # --------------------------------------------------------
    # FINAL ANSWER
    # --------------------------------------------------------

    lines.append("")
    lines.append("-" * 80)
    lines.append("FINAL LLM ANSWER")
    lines.append("-" * 80)
    lines.append(final_answer)

    # --------------------------------------------------------
    # END
    # --------------------------------------------------------

    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("Interactive Hotel Agent Test")
    print("=" * 60)

    print(f"\nQuestion:\n{QUESTION}")

    print("\nRunning Agent...\n")

    try:
        agent = create_hotel_agent()

        start_time = datetime.now()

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

        elapsed_seconds = (
            datetime.now() - start_time
        ).total_seconds()

        messages = result.get("messages", [])

        report = format_report(
            question=QUESTION,
            messages=messages,
            elapsed_seconds=elapsed_seconds,
        )

        OUTPUT_FILE.write_text(
            report,
            encoding="utf-8",
        )

        # ----------------------------------------------------
        # TERMINAL SUMMARY
        # ----------------------------------------------------

        print("=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(extract_final_answer(messages))

        print("\n" + "=" * 60)
        print("TOOLS USED")
        print("=" * 60)

        tool_calls = extract_tool_calls(messages)

        if not tool_calls:
            print("No tool was used.")
        else:
            for call in tool_calls:
                print(f"- {call['tool']}")
                print(f"  Arguments: {call['arguments']}")

        print("\n" + "=" * 60)
        print("REPORT")
        print("=" * 60)
        print(f"{OUTPUT_FILE}")
        print(f"Execution time: {elapsed_seconds:.2f} seconds")

    except Exception as exc:

        error_report = (
            "=" * 80
            + "\n"
            + "HOTEL AGENT INTERACTIVE TEST - ERROR\n"
            + "=" * 80
            + "\n\n"
            + f"Question:\n{QUESTION}\n\n"
            + f"Error type: {type(exc).__name__}\n"
            + f"Error:\n{exc}\n"
        )

        OUTPUT_FILE.write_text(
            error_report,
            encoding="utf-8",
        )

        print("\nAgent execution failed.")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error: {exc}")
        print(f"Error report: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()