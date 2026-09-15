from __future__ import annotations

from langchain_core.tools import tool

from tools.date_tool import convert_date_to_gregorian


@tool
def convert_date_to_gregorian_tool(value: str) -> str:
    """
    Convert a Persian/Jalali date to Gregorian YYYY-MM-DD format.
    """

    try:
        return convert_date_to_gregorian(value)

    except ValueError as exc:
        return f"تاریخ وارد‌شده نامعتبر است: {exc}"

    except Exception:
        return "خطا در تبدیل تاریخ: امکان پردازش تاریخ وارد‌شده وجود ندارد."


DATE_TOOLS = [
    convert_date_to_gregorian_tool,
]