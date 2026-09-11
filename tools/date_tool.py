from datetime import date

import jdatetime


def convert_date_to_gregorian(value: str) -> str:
    """
    Convert a Jalali (Persian) date to Gregorian ISO format.

    Accepts:
    - Jalali: YYYY/MM/DD
    - Jalali: YYYY-MM-DD
    - Gregorian: YYYY-MM-DD

    Returns:
        Gregorian date in YYYY-MM-DD format.
    """
    value = value.strip()

    if not value:
        raise ValueError("تاریخ نمی‌تواند خالی باشد.")

    normalized = value.replace("/", "-")

    parts = normalized.split("-")

    if len(parts) != 3:
        raise ValueError(
            "فرمت تاریخ نامعتبر است. از YYYY/MM/DD یا YYYY-MM-DD استفاده کنید."
        )

    try:
        year, month, day = map(int, parts)
    except ValueError as exc:
        raise ValueError("تاریخ شامل مقدار عددی نامعتبر است.") from exc

    # Gregorian date
    if year >= 1700:
        try:
            return date(year, month, day).isoformat()
        except ValueError as exc:
            raise ValueError("تاریخ میلادی نامعتبر است.") from exc

    # Jalali date
    try:
        jalali_date = jdatetime.date(year, month, day)
        gregorian_date = jalali_date.togregorian()
        return gregorian_date.isoformat()
    except ValueError as exc:
        raise ValueError("تاریخ شمسی نامعتبر است.") from exc