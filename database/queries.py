
MAX_QUERY_RESULTS = 50

def search_hotels(name=None, city=None, star_rating=None):
    query = """
        SELECT
            id,
            name,
            city,
            star_rating
        FROM hotel_hotel
    """

    conditions = []
    params = []

    if name:
        conditions.append("name ILIKE %s")
        params.append(f"%{name}%")

    if city:
        conditions.append("city ILIKE %s")
        params.append(f"%{city}%")

    if star_rating is not None:
        conditions.append("star_rating = %s")
        params.append(star_rating)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += f"""
        ORDER BY name
        LIMIT {MAX_QUERY_RESULTS}
    """

    return query, params


def search_rooms(
    hotel_name=None,
    city=None,
    min_capacity=None,
    max_price=None,
):
    query = """
        SELECT
            r.id,
            r.hotel_id,
            h.name AS hotel_name,
            h.city,
            r.room_number,
            r.capacity,
            r.price_per_night
        FROM hotel_room AS r
        JOIN hotel_hotel AS h
            ON h.id = r.hotel_id
    """

    conditions = []
    params = []

    if hotel_name:
        conditions.append("h.name ILIKE %s")
        params.append(f"%{hotel_name}%")

    if city:
        conditions.append("h.city ILIKE %s")
        params.append(f"%{city}%")

    if min_capacity is not None:
        conditions.append("r.capacity >= %s")
        params.append(min_capacity)

    if max_price is not None:
        conditions.append("r.price_per_night <= %s")
        params.append(max_price)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += f"""
        ORDER BY
            h.name,
            r.price_per_night
        LIMIT {MAX_QUERY_RESULTS}
    """

    return query, params


def check_room_availability(
    check_in,
    check_out,
    hotel_name=None,
    city=None,
    min_capacity=None,
):
    if check_in >= check_out:
        raise ValueError("check_in must be before check_out.")

    query = """
        SELECT
            r.id AS room_id,
            r.hotel_id,
            h.name AS hotel_name,
            h.city,
            r.room_number,
            r.capacity,
            r.price_per_night
        FROM hotel_room AS r
        JOIN hotel_hotel AS h
            ON h.id = r.hotel_id
        WHERE NOT EXISTS (
            SELECT 1
            FROM hotel_booking AS b
            WHERE b.room_id = r.id
              AND b.check_in < %s
              AND b.check_out > %s
        )
    """

    conditions = []
    params = [
        check_out,
        check_in,
    ]

    if hotel_name:
        conditions.append("h.name ILIKE %s")
        params.append(f"%{hotel_name}%")

    if city:
        conditions.append("h.city ILIKE %s")
        params.append(f"%{city}%")

    if min_capacity is not None:
        conditions.append("r.capacity >= %s")
        params.append(min_capacity)

    if conditions:
        query += " AND " + " AND ".join(conditions)

    query += f"""
        ORDER BY
            h.name,
            r.price_per_night
        LIMIT {MAX_QUERY_RESULTS}
    """

    return query, params


def get_customer_bookings(
    first_name=None,
    last_name=None,
):
    query = """
        SELECT
            b.id AS booking_id,
            c.first_name || ' ' || c.last_name AS customer,
            h.name AS hotel,
            r.room_number,
            b.booking_date,
            b.check_in,
            b.check_out
        FROM hotel_booking AS b
        JOIN hotel_customer AS c
            ON c.id = b.customer_id
        JOIN hotel_room AS r
            ON r.id = b.room_id
        JOIN hotel_hotel AS h
            ON h.id = r.hotel_id
    """

    conditions = []
    params = []

    if first_name:
        conditions.append("c.first_name ILIKE %s")
        params.append(f"%{first_name}%")

    if last_name:
        conditions.append("c.last_name ILIKE %s")
        params.append(f"%{last_name}%")

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += f"""
        ORDER BY b.check_in DESC
        LIMIT {MAX_QUERY_RESULTS}
    """

    return query, params


def get_booking(booking_id):
    query = """
        SELECT
            b.id AS booking_id,

            c.id AS customer_id,
            c.first_name,
            c.last_name,

            h.id AS hotel_id,
            h.name AS hotel_name,
            h.city,

            r.id AS room_id,
            r.room_number,
            r.capacity,
            r.price_per_night,

            b.booking_date,
            b.check_in,
            b.check_out

        FROM hotel_booking AS b

        JOIN hotel_customer AS c
            ON c.id = b.customer_id

        JOIN hotel_room AS r
            ON r.id = b.room_id

        JOIN hotel_hotel AS h
            ON h.id = r.hotel_id

        WHERE b.id = %s
    """

    params = [booking_id]

    return query, params