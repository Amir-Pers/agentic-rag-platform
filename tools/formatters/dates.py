from __future__ import annotations

from datetime import date

import jdatetime


def format_date(value: str, locale: str = "en-US") -> str:
    """Format an ISO date according to the requested locale."""

    parsed = date.fromisoformat(value)

    if locale == "fa-IR":
        jalali = jdatetime.date.fromgregorian(date=parsed)
        return jalali.strftime("%Y/%m/%d")

    return value