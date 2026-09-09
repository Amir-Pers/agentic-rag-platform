"""
Run with:
    python -m agent.tests.phase18.test_agent_sql_integration
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from agent.agent import create_hotel_agent


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "sql_agent_integration.json"


DYNAMIC_AVAILABILITY = "__AVAILABILITY__"
DYNAMIC_INVALID_DATE_RANGE = "__INVALID_DATE_RANGE__"


SCENARIOS = [
    {
        "scenario": "Search hotels",
        "question": "هتل‌های ۵ ستاره تهران را به من معرفی کن.",
        "expected_tool": "search_hotels",
    },
    {
        "scenario": "Search hotels - unknown city",
        "question": "هتل‌های شهر قم را به من معرفی کن.",
        "expected_tool": "search_hotels",
    },
    {
        "scenario": "Search rooms",
        "question": (
            "در تهران اتاق‌هایی با ظرفیت حداقل ۳ نفر "
            "و حداکثر قیمت ۲۰۰ پیدا کن."
        ),
        "expected_tool": "search_rooms",
    },
    {
        "scenario": "Search rooms - invalid max price",
        "question": "در تهران اتاقی با حداکثر قیمت منفی ۵۰- پیدا کن.",
        "expected_tool": "search_rooms",
    },
    {
        "scenario": "Search rooms - invalid min capacity",
        "question": "در تهران اتاقی با ظرفیت منفی ۲- نفر پیدا کن.",
        "expected_tool": "search_rooms",
    },
    {
        "scenario": "Check room availability",
        "question": DYNAMIC_AVAILABILITY,
        "expected_tool": "check_room_availability",
    },
    {
        "scenario": "Check room availability - invalid date range",
        "question": DYNAMIC_INVALID_DATE_RANGE,
        "expected_tool": "check_room_availability",
    },
    {
        "scenario": "Get customer bookings",
        "question": "رزروهای زهرا احمدی را به من نشان بده.",
        "expected_tool": "get_customer_bookings",
    },
    {
        "scenario": "Get booking",
        "question": "جزئیات رزرو شماره 1 را به من بگو.",
        "expected_tool": "get_booking",
    },
]


def build_scenarios() -> list[dict]:
    """
    Build dynamic scenarios such as room availability dates.
    """

    scenarios = []

    check_in = date.today() + timedelta(days=10)
    check_out = check_in + timedelta(days=3)

    availability_question = (
        f"برای بازه {check_in.isoformat()} تا "
        f"{check_out.isoformat()}، اتاق‌های قابل رزرو "
        f"در تهران را پیدا کن."
    )

    invalid_check_in = date.today() + timedelta(days=15)
    invalid_check_out = invalid_check_in - timedelta(days=2)

    invalid_date_range_question = (
        f"برای بازه {invalid_check_in.isoformat()} تا "
        f"{invalid_check_out.isoformat()}، اتاق‌های قابل رزرو "
        f"در تهران را پیدا کن."
    )

    dynamic_questions = {
        DYNAMIC_AVAILABILITY: availability_question,
        DYNAMIC_INVALID_DATE_RANGE: invalid_date_range_question,
    }

    for scenario in SCENARIOS:
        scenario = scenario.copy()

        if scenario["question"] in dynamic_questions:
            scenario["question"] = dynamic_questions[
                scenario["question"]
            ]

        scenarios.append(scenario)

    return scenarios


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
                    "arguments": call.get("args", {}),
                }
            )

    return tool_calls


def extract_tool_results(messages: list) -> list[dict]:
    tool_results = []

    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue

        tool_results.append(
            {
                "tool": getattr(message, "name", None),
                "content": str(
                    getattr(message, "content", "")
                ),
            }
        )

    return tool_results


def extract_final_answer(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) != "ai":
            continue

        content = getattr(message, "content", "")

        if content:
            return content

    return ""


def run_scenario(
    agent,
    *,
    scenario_name: str,
    question: str,
    expected_tool: str,
) -> dict:

    output = {
        "scenario": scenario_name,
        "question": question,
        "expected_tool": expected_tool,
        "tool_calls": [],
        "tool_results": [],
        "answer": "",
    }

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

        messages = result["messages"]

        output["tool_calls"] = extract_tool_calls(messages)
        output["tool_results"] = extract_tool_results(messages)
        output["answer"] = extract_final_answer(messages)

    except Exception as exc:
        output["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }

    return output


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    agent = create_hotel_agent()

    scenarios = build_scenarios()

    results = []

    for scenario in scenarios:
        print(f"Running: {scenario['scenario']}")

        result = run_scenario(
            agent,
            scenario_name=scenario["scenario"],
            question=scenario["question"],
            expected_tool=scenario["expected_tool"],
        )

        results.append(result)

    output = {
        "model": "agent",
        "scenarios": results,
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()