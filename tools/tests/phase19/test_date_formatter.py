"""
Run with:
    python -m tools.tests.phase19.test_date_formatter
"""

from tools.formatters.dates import format_date


def main():
    print("=" * 60)
    print("DATE FORMATTER TEST")
    print("=" * 60)

    gregorian = "2026-09-11"

    english = format_date(
        gregorian,
        locale="en-US",
    )

    persian = format_date(
        gregorian,
        locale="fa-IR",
    )

    print(f"Gregorian: {english}")
    print(f"Persian:   {persian}")

    assert english == "2026-09-11"

    assert persian == "1405/06/20"

    print("=" * 60)
    print("PASS")


if __name__ == "__main__":
    main()