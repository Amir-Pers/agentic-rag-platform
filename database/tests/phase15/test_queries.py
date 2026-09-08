"""
Run with:
    python database/tests/phase15/test_queries.py
"""

import sys
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Database imports
# ---------------------------------------------------------------------------

from database.executor import execute_query
from database.queries import (
    search_hotels,
    search_rooms,
    check_room_availability,
    get_customer_bookings,
    get_booking,
)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "test_queries.txt"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_rows(rows, limit=5):
    print(f"ROWS: {len(rows)}")
    print()

    print(f"FIRST {min(limit, len(rows))} ROWS:")

    for row in rows[:limit]:
        print(row)


def run_query_test(test_name, query_builder, *args, **kwargs):
    print()
    print("=" * 70)
    print(test_name)
    print("=" * 70)

    query, params = query_builder(*args, **kwargs)

    print("QUERY:")
    print(query.strip())

    print()
    print("PARAMS:")
    print(params)

    rows = execute_query(query, params)

    print()
    print_rows(rows)

    return rows


# ---------------------------------------------------------------------------
# Real database data helpers
# ---------------------------------------------------------------------------

def get_real_booking_id():
    """
    Get an existing booking ID directly from the real database.

    This avoids hard-coding booking IDs because PostgreSQL sequences
    may continue from previous seed operations.
    """

    query = """
        SELECT id
        FROM hotel_booking
        ORDER BY id
        LIMIT 1;
    """

    rows = execute_query(query)

    if not rows:
        raise AssertionError(
            "No bookings found in hotel_booking. "
            "Run the seed command first."
        )

    return rows[0][0]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_search_hotels():
    """
    Test search_hotels() using real seeded hotel data.
    """

    # All hotels
    rows = run_query_test(
        "SEARCH HOTELS - ALL",
        search_hotels,
    )

    assert len(rows) > 0, "Expected at least one hotel."

    # Tehran hotels
    rows = run_query_test(
        "SEARCH HOTELS - CITY FILTER",
        search_hotels,
        city="تهران",
    )

    assert len(rows) == 2, (
        f"Expected 2 Tehran hotels, got {len(rows)}."
    )

    # Five-star hotels
    rows = run_query_test(
        "SEARCH HOTELS - STAR RATING FILTER",
        search_hotels,
        star_rating=5,
    )

    assert len(rows) == 9, (
        f"Expected 9 five-star hotels, got {len(rows)}."
    )

    # Name search
    rows = run_query_test(
        "SEARCH HOTELS - NAME FILTER",
        search_hotels,
        name="اسپیناس",
    )

    assert len(rows) == 1, (
        f"Expected 1 Espinas hotel, got {len(rows)}."
    )

    assert rows[0][1] == "هتل اسپیناس پالاس"


def test_search_rooms():
    """
    Test search_rooms() using real seeded room data.
    """

    # All rooms
    rows = run_query_test(
        "SEARCH ROOMS - ALL",
        search_rooms,
    )

    assert len(rows) == 50, (
        f"Expected 80 rooms, got {len(rows)}."
    )

    # Tehran rooms
    rows = run_query_test(
        "SEARCH ROOMS - CITY FILTER",
        search_rooms,
        city="تهران",
    )

    assert len(rows) == 16, (
        f"Expected 16 Tehran rooms, got {len(rows)}."
    )

    # Rooms for Espinas Palace
    rows = run_query_test(
        "SEARCH ROOMS - HOTEL FILTER",
        search_rooms,
        hotel_name="اسپیناس پالاس",
    )

    assert len(rows) == 8, (
        f"Expected 8 Espinas rooms, got {len(rows)}."
    )

    # Rooms with capacity >= 4
    rows = run_query_test(
        "SEARCH ROOMS - CAPACITY FILTER",
        search_rooms,
        min_capacity=4,
    )

    assert len(rows) == 20, (
        f"Expected 20 rooms with capacity >= 4, got {len(rows)}."
    )

    # Rooms with price <= 150
    rows = run_query_test(
        "SEARCH ROOMS - PRICE FILTER",
        search_rooms,
        max_price=150,
    )

    # Every normal hotel has 3 rooms <= 150:
    # 80, 120, 140
    # 9 normal hotels × 3 = 27
    #
    # Burj Al Arab has no room <= 150.
    assert len(rows) == 27, (
        f"Expected 27 rooms with price <= 150, got {len(rows)}."
    )


def test_check_room_availability():
    """
    Test room availability against the real booking data.

    Seed data guarantees:
    - Espinas room 102 is currently booked.
    - Espinas room 101 has only a past booking and is available.
    """

    today = date.today()

    # -----------------------------------------------------------------------
    # Current availability
    # -----------------------------------------------------------------------

    rows = run_query_test(
        "CHECK ROOM AVAILABILITY - CURRENT",
        check_room_availability,
        today,
        today + timedelta(days=2),
        hotel_name="اسپیناس پالاس",
    )

    assert len(rows) == 7, (
        f"Expected 7 currently available Espinas rooms, got {len(rows)}."
    )

    room_numbers = {row[4] for row in rows}

    assert "102" not in room_numbers, (
        "Room 102 should currently be unavailable."
    )

    assert "101" in room_numbers, (
        "Room 101 should currently be available."
    )

    # -----------------------------------------------------------------------
    # Future availability
    # -----------------------------------------------------------------------

    rows = run_query_test(
        "CHECK ROOM AVAILABILITY - FUTURE",
        check_room_availability,
        today + timedelta(days=10),
        today + timedelta(days=12),
        hotel_name="اسپیناس پالاس",
    )

    # Room 103 is booked from today+10 through today+15,
    # so it must not appear.
    room_numbers = {row[4] for row in rows}

    assert "103" not in room_numbers, (
        "Room 103 should be unavailable during its future booking."
    )

    # -----------------------------------------------------------------------
    # Capacity filter
    # -----------------------------------------------------------------------

    rows = run_query_test(
        "CHECK ROOM AVAILABILITY - CAPACITY FILTER",
        check_room_availability,
        today,
        today + timedelta(days=2),
        hotel_name="اسپیناس پالاس",
        min_capacity=3,
    )

    for row in rows:
        capacity = row[5]

        assert capacity >= 3, (
            f"Expected capacity >= 3, got {capacity}."
        )


def test_get_customer_bookings():
    """
    Test customer booking queries using real seeded customers/bookings.
    """

    # All bookings
    rows = run_query_test(
        "GET CUSTOMER BOOKINGS - ALL",
        get_customer_bookings,
    )

    assert len(rows) == 14, (
        f"Expected 14 bookings, got {len(rows)}."
    )

    # Customer first-name filter
    rows = run_query_test(
        "GET CUSTOMER BOOKINGS - FIRST NAME FILTER",
        get_customer_bookings,
        first_name="رضا",
    )

    assert len(rows) == 1, (
        f"Expected 1 booking for رضا, got {len(rows)}."
    )

    assert rows[0][1] == "رضا حسینی"

    # Customer last-name filter
    rows = run_query_test(
        "GET CUSTOMER BOOKINGS - LAST NAME FILTER",
        get_customer_bookings,
        last_name="حسینی",
    )

    assert len(rows) == 1, (
        f"Expected 1 booking for حسینی, got {len(rows)}."
    )

    assert rows[0][1] == "رضا حسینی"


def test_get_booking():
    """
    Test get_booking() using an actual booking ID from PostgreSQL.
    """

    booking_id = get_real_booking_id()

    print()
    print("=" * 70)
    print("GET BOOKING - REAL BOOKING ID")
    print("=" * 70)

    print(f"BOOKING ID FROM DATABASE: {booking_id}")

    query, params = get_booking(booking_id)

    print()
    print("QUERY:")
    print(query.strip())

    print()
    print("PARAMS:")
    print(params)

    rows = execute_query(query, params)

    print()
    print_rows(rows)

    assert len(rows) == 1, (
        f"Expected exactly 1 booking, got {len(rows)}."
    )

    assert rows[0][0] == booking_id, (
        "Returned booking ID does not match requested booking ID."
    )

    # Non-existing booking ID
    rows = run_query_test(
        "GET BOOKING - NON EXISTING ID",
        get_booking,
        999999999,
    )

    assert len(rows) == 0, (
        "Expected no result for a non-existing booking ID."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("PHASE 15 - DATABASE QUERY TESTS")
    print("=" * 70)

    print()
    print(f"Test date: {date.today().isoformat()}")

    test_search_hotels()
    test_search_rooms()
    test_check_room_availability()
    test_get_customer_bookings()
    test_get_booking()

    print()
    print("=" * 70)
    print("ALL PHASE 15 QUERY TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with OUTPUT_FILE.open("w", encoding="utf-8") as output_file:
            with redirect_stdout(output_file):
                main()

    except Exception as exc:
        print()
        print("=" * 70)
        print("PHASE 15 QUERY TESTS FAILED")
        print("=" * 70)
        print()
        print(f"{type(exc).__name__}: {exc}")
        print()
        print(f"Full output: {OUTPUT_FILE}")

        raise

    print("Phase 15 database query tests completed successfully.")
    print(f"Output saved to: {OUTPUT_FILE}")