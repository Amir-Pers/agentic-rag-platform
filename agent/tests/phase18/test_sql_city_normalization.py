"""
Run with:
    python -m agent.tests.phase18.test_sql_city_normalization
"""

from tools.sql_tool import search_hotels


def main():
    print("SQL Tool city normalization test")
    print("=" * 60)

    inputs = [
        "تهران",
        "Tehran",
        "tehran",
        " TEHRAN ",
    ]

    results = {}

    for city in inputs:
        try:
            result = search_hotels(
                city=city,
                star_rating=5,
            )

            results[city] = result

            print(f"\nInput city: {city!r}")
            print(f"Result count: {len(result)}")
            print(result)

        except Exception as exc:
            print(
                f"\n[ERROR] city={city!r} "
                f"{type(exc).__name__}: {exc}"
            )
            return

    print("\n" + "=" * 60)
    print("Comparing results...")

    reference = results[inputs[0]]

    all_equal = all(
        result == reference
        for result in results.values()
    )

    if all_equal:
        print("[PASS] All city variants returned identical results.")
    else:
        print("[FAIL] City variants returned different results.")

    print("=" * 60)

    if all_equal:
        print("City normalization works through SQL Tool.")
    else:
        print("City normalization is NOT working through SQL Tool.")


if __name__ == "__main__":
    main()