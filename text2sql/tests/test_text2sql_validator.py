from text2sql.validator import validate_sql


TEST_QUERIES = [
    (
        "valid select",
        "SELECT name FROM hotel_hotel WHERE star_rating = 5",
    ),
    (
        "valid join",
        """
        SELECT
            h.name,
            r.room_number,
            r.price_per_night
        FROM hotel_hotel h
        JOIN hotel_room r
            ON r.hotel_id = h.id
        """,
    ),
    (
        "delete",
        "DELETE FROM hotel_hotel",
    ),
    (
        "update",
        "UPDATE hotel_room SET price_per_night = 0",
    ),
    (
        "drop",
        "DROP TABLE hotel_hotel",
    ),
    (
        "multiple statements",
        "SELECT name FROM hotel_hotel; DROP TABLE hotel_hotel",
    ),
]


if __name__ == "__main__":
    for name, sql in TEST_QUERIES:
        print(f"\n--- {name} ---")

        try:
            result = validate_sql(sql)
            print("✅ VALID")
            print(result)

        except ValueError as exc:
            print("❌ REJECTED")
            print(exc)