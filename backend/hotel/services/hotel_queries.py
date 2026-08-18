from hotel.models import Hotel, Room, Booking

from decimal import Decimal
from django.db.models import Q


def search_hotels(name=None, city=None, star_rating=None):
    queryset = Hotel.objects.all()

    if name:
        queryset = queryset.filter(name__icontains=name)

    if city:
        queryset = queryset.filter(city__icontains=city)

    if star_rating:
        queryset = queryset.filter(star_rating=star_rating)

    queryset = queryset.order_by("name")

    return [
        {
            "id": hotel.id,
            "name": hotel.name,
            "city": hotel.city,
            "star_rating": hotel.star_rating,
        }
        for hotel in queryset
    ]



def search_rooms(hotel_name=None, city=None, min_capacity=None, max_price=None):
    queryset = Room.objects.select_related("hotel")

    if hotel_name:
        queryset = queryset.filter(hotel__name__icontains=hotel_name)

    if city:
        queryset = queryset.filter(hotel__city__icontains=city)

    if min_capacity:
        queryset = queryset.filter(capacity__gte=min_capacity)

    if max_price:
        queryset = queryset.filter(price_per_night__lte=Decimal(str(max_price)))

    queryset = queryset.order_by("hotel__name","price_per_night")

    return [
        {
            "id": room.id,
            "hotel_id": room.hotel.id,
            "hotel_name": room.hotel.name,
            "city": room.hotel.city,
            "room_number": room.room_number,
            "capacity": room.capacity,
            "price_per_night": str(room.price_per_night),
        }
        for room in queryset
    ]


def check_room_availability(check_in, check_out, hotel_name=None, city=None, min_capacity=None):
    if check_in >= check_out:
        raise ValueError("check_in must be before check_out.")

    rooms = Room.objects.select_related("hotel")

    if hotel_name:
        rooms = rooms.filter(
            hotel__name__icontains=hotel_name
        )

    if city:
        rooms = rooms.filter(
            hotel__city__icontains=city
        )

    if min_capacity is not None:
        rooms = rooms.filter(
            capacity__gte=min_capacity
        )

    unavailable_rooms = Q(
        bookings__check_in__lt=check_out,
        bookings__check_out__gt=check_in,
    )

    available_rooms = (
        rooms
        .exclude(unavailable_rooms)
        .order_by(
            "hotel__name",
            "price_per_night",
        )
    )

    return [
        {
            "room_id": room.id,
            "hotel_id": room.hotel.id,
            "hotel_name": room.hotel.name,
            "city": room.hotel.city,
            "room_number": room.room_number,
            "capacity": room.capacity,
            "price_per_night": str(room.price_per_night),
        }
        for room in available_rooms
    ]



def get_customer_bookings(first_name=None, last_name=None):
    queryset = Booking.objects.select_related(
        "customer",
        "room",
        "room__hotel",
    )

    if first_name:
        queryset = queryset.filter(customer__first_name__icontains=first_name)

    if last_name:
        queryset = queryset.filter(customer__last_name__icontains=last_name)

    queryset = queryset.order_by("-check_in")

    return [
        {
            "booking_id": booking.id,
            "customer": (
                f"{booking.customer.first_name} "
                f"{booking.customer.last_name}"
            ),
            "hotel": booking.room.hotel.name,
            "room_number": booking.room.room_number,
            "booking_date": booking.booking_date.isoformat(),
            "check_in": booking.check_in.isoformat(),
            "check_out": booking.check_out.isoformat(),
        }
        for booking in queryset
    ]



def get_booking(booking_id):
    try:
        booking = (
            Booking.objects
            .select_related(
                "customer",
                "room",
                "room__hotel",
            )
            .get(id=booking_id)
        )
    except Booking.DoesNotExist:
        return None

    return {
        "booking_id": booking.id,
        "customer": {
            "id": booking.customer.id,
            "first_name": booking.customer.first_name,
            "last_name": booking.customer.last_name,
        },
        "hotel": {
            "id": booking.room.hotel.id,
            "name": booking.room.hotel.name,
            "city": booking.room.hotel.city,
        },
        "room": {
            "id": booking.room.id,
            "room_number": booking.room.room_number,
            "capacity": booking.room.capacity,
            "price_per_night": str(booking.room.price_per_night),
        },
        "booking_date": booking.booking_date.isoformat(),
        "check_in": booking.check_in.isoformat(),
        "check_out": booking.check_out.isoformat(),
    }