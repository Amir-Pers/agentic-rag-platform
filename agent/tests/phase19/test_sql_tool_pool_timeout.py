"""
Run with:
    python -m agent.tests.phase19.test_sql_tool_pool_timeout
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from psycopg_pool import PoolTimeout

from agent.tools.sql_tools import search_hotels


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def test_sql_tool_pool_timeout() -> None:
    output_file = (
        OUTPUT_DIR
        / f"sql_tool_pool_timeout_{datetime.now():%Y%m%d_%H%M%S}.txt"
    )

    expected_message = (
        "خطا در دسترسی به پایگاه داده: "
        "پایگاه داده در حال حاضر در دسترس نیست."
    )

    try:
        with patch(
            "tools.sql_tool.execute_query",
            side_effect=PoolTimeout("simulated pool timeout"),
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
            "TEST: SQL Tool PoolTimeout\n"
            "STATUS: PASS\n\n"
            f"Tool result:\n{result}\n",
            encoding="utf-8",
        )

    except Exception as exc:
        output_file.write_text(
            "TEST: SQL Tool PoolTimeout\n"
            "STATUS: FAIL\n\n"
            f"Error:\n{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    test_sql_tool_pool_timeout()