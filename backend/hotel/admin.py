from django.contrib import admin

from hotel.models import Hotel, Room, Customer, Booking


class HotelAdmin(admin.ModelAdmin):
    list_display = ["id", "name", "city", "star_rating"]
    search_fields = ["name", "city"]
    list_filter = ["star_rating"]
    ordering = ["name"]


class RoomAdmin(admin.ModelAdmin):
    list_display = ["id", "hotel", "room_number", "capacity", "price_per_night"]
    search_fields = ["hotel__name", "room_number"]
    list_filter = ["capacity"]
    ordering = ["hotel", "room_number"]


class CustomerAdmin(admin.ModelAdmin):
    list_display = ["id", "first_name", "last_name"]
    search_fields = ["first_name", "last_name"]


class BookingAdmin(admin.ModelAdmin):
    list_display = ["id", "customer", "room", "booking_date", "check_in", "check_out"]
    search_fields = ["customer__last_name", "customer__first_name", "room__room_number", "room__hotel__name"]


admin.site.register(Hotel, HotelAdmin)
admin.site.register(Room, RoomAdmin)
admin.site.register(Customer, CustomerAdmin)
admin.site.register(Booking, BookingAdmin)

