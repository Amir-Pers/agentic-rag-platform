"""
To Run:
    python manage.py seed_data --clear
"""

from datetime import date, timedelta
from decimal import Decimal

from django.core.management.base import BaseCommand
from django.db import transaction

from hotel.models import Hotel, Room, Customer, Booking


class Command(BaseCommand):
    help = "Populate the database with deterministic sample hotel data."

    def add_arguments(self, parser):
        parser.add_argument(
            "--clear",
            action="store_true",
            help="Clear existing hotel data before seeding.",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        if options["clear"]:
            self.clear_data()

        self.stdout.write("Creating hotels...")
        hotels = self.create_hotels()

        self.stdout.write("Creating rooms...")
        rooms = self.create_rooms(hotels)

        self.stdout.write("Creating customers...")
        customers = self.create_customers()

        self.stdout.write("Creating bookings...")
        bookings = self.create_bookings(customers, rooms)

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS("Seed completed successfully."))
        self.stdout.write(f"Hotels:    {len(hotels)}")
        self.stdout.write(f"Rooms:     {len(rooms)}")
        self.stdout.write(f"Customers: {len(customers)}")
        self.stdout.write(f"Bookings:  {len(bookings)}")

    def clear_data(self):
        self.stdout.write("Clearing existing hotel data...")

        Booking.objects.all().delete()
        Room.objects.all().delete()
        Customer.objects.all().delete()
        Hotel.objects.all().delete()

        self.stdout.write(self.style.WARNING("Existing data cleared."))

    def create_hotels(self):
        hotels_data = [
            {
                "name": "هتل اسپیناس پالاس",
                "city": "تهران",
                "star_rating": 5,
                "phone": "+98-21-91000000",
                "email": "info@espinaspalace.com",
            },
            {
                "name": "هتل پارسیان آزادی",
                "city": "تهران",
                "star_rating": 5,
                "phone": "+98-21-44550000",
                "email": "reservation@azadihotel.com",
            },
            {
                "name": "هتل عباسی",
                "city": "اصفهان",
                "star_rating": 5,
                "phone": "+98-31-32225000",
                "email": "info@abbasihotel.ir",
            },
            {
                "name": "هتل درویشی",
                "city": "مشهد",
                "star_rating": 5,
                "phone": "+98-51-38500000",
                "email": "info@darvishihotel.com",
            },
            {
                "name": "هتل قصر طلایی",
                "city": "مشهد",
                "star_rating": 5,
                "phone": "+98-51-38400000",
                "email": "reservation@ghasretalaee.com",
            },
            {
                "name": "هتل چمران",
                "city": "شیراز",
                "star_rating": 5,
                "phone": "+98-71-38300000",
                "email": "info@chamranhotel.com",
            },
            {
                "name": "هتل داریوش",
                "city": "کیش",
                "star_rating": 5,
                "phone": "+98-76-44400000",
                "email": "info@dariushgrandhotel.com",
            },
            {
                "name": "هتل هیلتون استانبول",
                "city": "استانبول",
                "star_rating": 5,
                "phone": "+90-212-3156000",
                "email": "istanbul@hilton.com",
            },
            {
                "name": "هتل برج العرب",
                "city": "دبی",
                "star_rating": 7,
                "phone": "+971-4-3017777",
                "email": "reservations@burjalarab.com",
            },
            {
                "name": "هتل فور سیزنز باکو",
                "city": "باکو",
                "star_rating": 5,
                "phone": "+994-12-4042424",
                "email": "baku@fourseasons.com",
            },
        ]

        hotels = []

        for data in hotels_data:
            hotel = Hotel.objects.create(**data)
            hotels.append(hotel)

            self.stdout.write(
                f"  Created: {hotel.name} ({hotel.city})"
            )

        return hotels

    def create_rooms(self, hotels):
        """
        Create deterministic rooms for every hotel.

        All prices are in USD.
        Room numbers are fixed and predictable.
        """

        room_templates = [
            ("101", 1, Decimal("80.00")),
            ("102", 2, Decimal("120.00")),
            ("103", 2, Decimal("140.00")),
            ("201", 3, Decimal("180.00")),
            ("202", 4, Decimal("250.00")),
            ("301", 2, Decimal("160.00")),
            ("302", 3, Decimal("210.00")),
            ("401", 4, Decimal("300.00")),
        ]

        burj_room_templates = [
            ("101", 1, Decimal("500.00")),
            ("102", 2, Decimal("750.00")),
            ("103", 2, Decimal("900.00")),
            ("201", 3, Decimal("1200.00")),
            ("202", 4, Decimal("1800.00")),
            ("301", 2, Decimal("1000.00")),
            ("302", 3, Decimal("1500.00")),
            ("401", 4, Decimal("2500.00")),
        ]

        rooms = []

        for hotel in hotels:
            templates = (
                burj_room_templates
                if hotel.name == "هتل برج العرب"
                else room_templates
            )

            for room_number, capacity, price in templates:
                room = Room.objects.create(
                    hotel=hotel,
                    room_number=room_number,
                    capacity=capacity,
                    price_per_night=price,
                )
                rooms.append(room)

            self.stdout.write(
                f"  Created {len(templates)} rooms for {hotel.name}"
            )

        return rooms

    def create_customers(self):
        customers_data = [
            ("علی", "محمدی"),
            ("زهرا", "احمدی"),
            ("رضا", "حسینی"),
            ("مریم", "کریمی"),
            ("امیر", "رضایی"),
            ("سارا", "موسوی"),
            ("حسین", "نوری"),
            ("فاطمه", "جعفری"),
            ("محمد", "کاظمی"),
            ("نگار", "صادقی"),
            ("پارسا", "اکبری"),
            ("نازنین", "فرهادی"),
            ("آرین", "مرادی"),
            ("هلنا", "یوسفی"),
            ("کیان", "طاهری"),
            ("John", "Smith"),
            ("Emily", "Johnson"),
            ("Ahmed", "Al-Farsi"),
            ("Maria", "Garcia"),
            ("Chen", "Wei"),
        ]

        customers = [
            Customer.objects.create(
                first_name=first_name,
                last_name=last_name,
            )
            for first_name, last_name in customers_data
        ]

        return customers

    def create_bookings(self, customers, rooms):
        """
        Create deterministic bookings.

        Important:
        - No overlapping bookings for the same room.
        - Booking dates are always before check-in.
        - Some rooms are currently available.
        - Some rooms are currently booked.
        - Some rooms have multiple consecutive bookings.
        """

        today = date.today()

        bookings_data = [
            # Room 101 — past booking, currently available
            {
                "room_number": "101",
                "hotel_name": "هتل اسپیناس پالاس",
                "customer_index": 0,
                "booking_date_offset": -40,
                "check_in_offset": -30,
                "check_out_offset": -25,
            },

            # Room 102 — currently booked
            {
                "room_number": "102",
                "hotel_name": "هتل اسپیناس پالاس",
                "customer_index": 1,
                "booking_date_offset": -5,
                "check_in_offset": -1,
                "check_out_offset": 4,
            },

            # Room 103 — future booking
            {
                "room_number": "103",
                "hotel_name": "هتل اسپیناس پالاس",
                "customer_index": 2,
                "booking_date_offset": -10,
                "check_in_offset": 10,
                "check_out_offset": 15,
            },

            # Room 201 — consecutive bookings
            {
                "room_number": "201",
                "hotel_name": "هتل اسپیناس پالاس",
                "customer_index": 3,
                "booking_date_offset": -30,
                "check_in_offset": -20,
                "check_out_offset": -15,
            },
            {
                "room_number": "201",
                "hotel_name": "هتل اسپیناس پالاس",
                "customer_index": 4,
                "booking_date_offset": -12,
                "check_in_offset": -15,
                "check_out_offset": -5,
            },

            # Other hotels
            {
                "room_number": "101",
                "hotel_name": "هتل پارسیان آزادی",
                "customer_index": 5,
                "booking_date_offset": -8,
                "check_in_offset": 2,
                "check_out_offset": 6,
            },
            {
                "room_number": "102",
                "hotel_name": "هتل عباسی",
                "customer_index": 6,
                "booking_date_offset": -20,
                "check_in_offset": -10,
                "check_out_offset": -5,
            },
            {
                "room_number": "201",
                "hotel_name": "هتل درویشی",
                "customer_index": 7,
                "booking_date_offset": -3,
                "check_in_offset": 3,
                "check_out_offset": 8,
            },
            {
                "room_number": "101",
                "hotel_name": "هتل قصر طلایی",
                "customer_index": 8,
                "booking_date_offset": -15,
                "check_in_offset": -2,
                "check_out_offset": 3,
            },
            {
                "room_number": "301",
                "hotel_name": "هتل چمران",
                "customer_index": 9,
                "booking_date_offset": -25,
                "check_in_offset": -18,
                "check_out_offset": -12,
            },
            {
                "room_number": "102",
                "hotel_name": "هتل داریوش",
                "customer_index": 10,
                "booking_date_offset": -6,
                "check_in_offset": 7,
                "check_out_offset": 12,
            },
            {
                "room_number": "101",
                "hotel_name": "هتل هیلتون استانبول",
                "customer_index": 11,
                "booking_date_offset": -14,
                "check_in_offset": -7,
                "check_out_offset": -2,
            },
            {
                "room_number": "102",
                "hotel_name": "هتل برج العرب",
                "customer_index": 12,
                "booking_date_offset": -4,
                "check_in_offset": 5,
                "check_out_offset": 10,
            },
            {
                "room_number": "201",
                "hotel_name": "هتل فور سیزنز باکو",
                "customer_index": 13,
                "booking_date_offset": -9,
                "check_in_offset": 1,
                "check_out_offset": 5,
            },
        ]

        room_lookup = {
            (room.hotel.name, room.room_number): room
            for room in rooms
        }

        bookings = []

        for data in bookings_data:
            room = room_lookup[
                (data["hotel_name"], data["room_number"])
            ]

            customer = customers[data["customer_index"]]

            check_in = today + timedelta(
                days=data["check_in_offset"]
            )
            check_out = today + timedelta(
                days=data["check_out_offset"]
            )
            booking_date = today + timedelta(
                days=data["booking_date_offset"]
            )

            booking = Booking.objects.create(
                customer=customer,
                room=room,
                booking_date=booking_date,
                check_in=check_in,
                check_out=check_out,
            )

            bookings.append(booking)

        return bookings