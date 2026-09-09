"""
Run with:
    python -m agent.tests.phase18.test_agent_weather_error
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.tools.weather_tools import get_weather_tool


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "weather_tool_error_test.json"


def main() -> None:
    test_input = {
        "city": "",
        "forecast_days": 1,
    }

    error = None
    passed = False

    try:
        get_weather_tool.invoke(test_input)

    except Exception as exc:
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }

        passed = (
            isinstance(exc, ValueError)
            and str(exc) == "city must not be empty"
        )

    result = {
        "test": "Weather Tool invalid input",
        "input": test_input,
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