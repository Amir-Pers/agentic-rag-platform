"""
Run with:
    python -m agent.tests.phase18.test_city_normalization
"""

from tools.validation import normalize_city


TEST_CASES = [
    ("Tehran", "تهران"),
    ("tehran", "تهران"),
    (" TEHRAN ", "تهران"),
    ("تهران", "تهران"),
    ("Mashhad", "مشهد"),
    ("Isfahan", "اصفهان"),
    ("Esfahan", "اصفهان"),
    ("Shiraz", "شیراز"),
    ("Tabriz", "تبریز"),
    ("Istanbul", "استانبول"),
    ("Baku", "باکو"),
    ("رودهن", "رودهن"),
    ("Rudehen", "Rudehen"),
    (None, None),
]


def main():
    passed = 0
    failed = 0

    print("City normalization test")
    print("=" * 60)

    for value, expected in TEST_CASES:
        try:
            result = normalize_city(value)

            if result == expected:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"

            print(
                f"[{status}] "
                f"input={value!r} "
                f"expected={expected!r} "
                f"result={result!r}"
            )

        except Exception as exc:
            failed += 1
            print(
                f"[FAIL] "
                f"input={value!r} "
                f"unexpected error: "
                f"{type(exc).__name__}: {exc}"
            )

    print("=" * 60)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {len(TEST_CASES)}")

    if failed == 0:
        print("All tests passed.")
    else:
        print("Some tests failed.")


if __name__ == "__main__":
    main()