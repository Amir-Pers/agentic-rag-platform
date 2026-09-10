"""
Phase 19 - Tool Selection Analysis.

This script analyzes whether the hotel agent selects
the expected tools for predefined questions.

Usage:
    python -m agent.tests.phase19.analyze_tool_selection
"""

from __future__ import annotations

from typing import Any

from agent.agent import create_hotel_agent


# -----------------------------------------------------------------------------
# Expected Tool Selection
# -----------------------------------------------------------------------------

TEST_CASES: list[dict[str, Any]] = [
    {
        "id": 1,
        "name": "SQL-only",
        "question": "چه هتل‌هایی در تهران داریم؟",
        "expected_tools": {
            "search_hotels",
        },
    },
    {
        "id": 2,
        "name": "RAG-only",
        "question": "قوانین کنسلی هتل قصر طلایی چیست؟",
        "expected_tools": {
            "search_hotel_knowledge_tool",
        },
    },
    {
        "id": 3,
        "name": "Weather-only",
        "question": "امروز هوای تهران چطور است؟",
        "expected_tools": {
            "get_weather_tool",
        },
    },
    {
        "id": 4,
        "name": "SQL + RAG",
        "question": (
            "هتل اسپیناس پالاس در تهران چه امکاناتی دارد "
            "و چه اتاق‌هایی برای آن ثبت شده است؟"
        ),
        "expected_tools": {
            "search_hotel_knowledge_tool",
            "search_rooms",
        },
    },
    {
        "id": 5,
        "name": "SQL + Weather",
        "question": (
            "فردا هوای تهران چطور است و "
            "چه هتل‌هایی در تهران داریم؟"
        ),
        "expected_tools": {
            "get_weather_tool",
            "search_hotels",
        },
    },
    {
        "id": 6,
        "name": "RAG + Weather",
        "question": (
            "قوانین کنسلی هتل قصر طلایی چیست "
            "و امروز هوای مشهد چطور است؟"
        ),
        "expected_tools": {
            "search_hotel_knowledge_tool",
            "get_weather_tool",
        },
    },
    {
        "id": 7,
        "name": "SQL + RAG + Weather",
        "question": (
            "هتل قصر طلایی در مشهد چه قوانین کنسلی دارد، "
            "چه اتاق‌هایی برای آن ثبت شده و "
            "امروز هوای مشهد چطور است؟"
        ),
        "expected_tools": {
            "search_hotel_knowledge_tool",
            "search_rooms",
            "get_weather_tool",
        },
    },
]


# -----------------------------------------------------------------------------
# Agent Execution
# -----------------------------------------------------------------------------

def extract_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    tool_calls: list[dict[str, Any]] = []

    for message in messages:
        message_tool_calls = getattr(message, "tool_calls", None)

        if not message_tool_calls:
            continue

        for call in message_tool_calls:
            tool_calls.append(
                {
                    "name": call.get("name"),
                    "args": call.get("args", {}),
                }
            )

    return tool_calls


def run_agent(question: str) -> dict[str, Any]:
    agent = create_hotel_agent()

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

        tool_calls = extract_tool_calls(messages)

        return {
            "tool_calls": tool_calls,
            "error": None,
        }

    except Exception as exc:
        return {
            "tool_calls": [],
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


# -----------------------------------------------------------------------------
# Analysis
# -----------------------------------------------------------------------------

def analyze_case(
    test_case: dict[str, Any],
) -> dict[str, Any]:

    result = run_agent(test_case["question"])

    expected_tools = set(test_case["expected_tools"])

    actual_tools = {
        call["name"]
        for call in result["tool_calls"]
        if call.get("name")
    }

    missing_tools = expected_tools - actual_tools
    unexpected_tools = actual_tools - expected_tools

    error = result["error"]

    passed = (
        error is None
        and not missing_tools
        and not unexpected_tools
    )

    return {
        "id": test_case["id"],
        "name": test_case["name"],
        "question": test_case["question"],
        "expected_tools": expected_tools,
        "actual_tools": actual_tools,
        "missing_tools": missing_tools,
        "unexpected_tools": unexpected_tools,
        "tool_calls": result["tool_calls"],
        "error": error,
        "passed": passed,
    }


# -----------------------------------------------------------------------------
# Formatting
# -----------------------------------------------------------------------------

def format_tools(tools: set[str]) -> str:
    if not tools:
        return "None"

    return "\n".join(
        f"  - {tool}"
        for tool in sorted(tools)
    )


def print_case_result(result: dict[str, Any]) -> None:
    print()
    print("=" * 70)
    print(
        f"CASE {result['id']} — "
        f"{result['name']}"
    )
    print("=" * 70)

    print("\nQuestion:")
    print(result["question"])

    print("\nExpected tools:")
    print(format_tools(result["expected_tools"]))

    print("\nActual tools:")
    print(format_tools(result["actual_tools"]))

    print("\nMissing tools:")
    print(format_tools(result["missing_tools"]))

    print("\nUnexpected tools:")
    print(format_tools(result["unexpected_tools"]))

    print("\nTool calls:")

    if result["tool_calls"]:
        for call in result["tool_calls"]:
            print(
                f"  - {call['name']} "
                f"{call['args']}"
            )
    else:
        print("  None")

    print("\nError:")

    if result["error"]:
        print(
            f"  {result['error']['type']}: "
            f"{result['error']['message']}"
        )
    else:
        print("  None")

    print("\nResult:")
    print("  PASS" if result["passed"] else "  FAIL")


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

def print_summary(results: list[dict[str, Any]]) -> None:
    total = len(results)
    passed = sum(
        1
        for result in results
        if result["passed"]
    )
    failed = total - passed

    missing_count = sum(
        len(result["missing_tools"])
        for result in results
    )

    unexpected_count = sum(
        len(result["unexpected_tools"])
        for result in results
    )

    print()
    print()
    print("=" * 70)
    print("TOOL SELECTION ANALYSIS")
    print("=" * 70)

    print(f"\nTotal cases:       {total}")
    print(f"Passed:            {passed}")
    print(f"Failed:            {failed}")
    print(f"Missing calls:     {missing_count}")
    print(f"Unexpected calls:  {unexpected_count}")

    print("\nCase summary:")

    for result in results:
        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"  {result['id']:>2}. "
            f"{result['name']:<22} "
            f"{status}"
        )

    print()
    print("=" * 70)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    print()
    print("=" * 70)
    print("PHASE 19 — TOOL SELECTION ANALYSIS")
    print("=" * 70)

    results: list[dict[str, Any]] = []

    for test_case in TEST_CASES:
        result = analyze_case(test_case)
        results.append(result)

        print_case_result(result)

    print_summary(results)


if __name__ == "__main__":
    main()