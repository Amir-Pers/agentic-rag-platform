"""
Run with:
    python -m agent.tests.phase19.test_sql_tool_exception
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from psycopg import Error as PsycopgError

from agent.tools.sql_tools import search_hotels


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def test_sql_tool_exception() -> None:
    output_file = (
        OUTPUT_DIR
        / f"sql_tool_exception_{datetime.now():%Y%m%d_%H%M%S}.txt"
    )

    expected_message = (
        "خطا در اجرای درخواست پایگاه داده: "
        "پایگاه داده نتوانست درخواست را پردازش کند."
    )

    try:
        with patch(
            "tools.sql_tool.execute_query",
            side_effect=PsycopgError("simulated database error"),
        ):
            result = search_hotels.invoke(
                {
                    "city": "تهران",
                }
            )

        assert result == expected_message, (
            f"Unexpected tool result:\n{result}"
        )

        output_file.write_text(
            "TEST: SQL Tool Exception\n"
            "STATUS: PASS\n\n"
            f"Tool result:\n{result}\n",
            encoding="utf-8",
        )

    except Exception as exc:
        output_file.write_text(
            "TEST: SQL Tool Exception\n"
            "STATUS: FAIL\n\n"
            f"Error:\n{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    test_sql_tool_exception()