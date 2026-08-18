from django.db import models

class Hotel(models.Model):

    class StarRating(models.IntegerChoices):
        ONE = 1, "1 Star"
        TWO = 2, "2 Stars"
        THREE = 3, "3 Stars"
        FOUR = 4, "4 Stars"
        FIVE = 5, "5 Stars"
        SIX = 6, "6 Stars"
        SEVEN = 7, "7 Stars"

    name = models.CharField(max_length=255)
    city = models.CharField(max_length=255)
    star_rating = models.IntegerField(choices=StarRating.choices)
    phone = models.CharField(max_length=30, blank=True)
    email = models.EmailField(blank=True)

    def __str__(self):
        return self.name


class Room(models.Model):

    hotel = models.ForeignKey(Hotel, on_delete=models.CASCADE, related_name="rooms",)
    room_number = models.CharField(max_length=20)
    capacity = models.PositiveSmallIntegerField()
    price_per_night = models.DecimalField(max_digits=10, decimal_places=2,)

    def __str__(self):
        return self.room_number
    

class Customer(models.Model):
    first_name = models.CharField(max_length=100)
    last_name = models.CharField(max_length=100)

    def __str__(self):
        return f"{self.first_name} {self.last_name}"


class Booking(models.Model):
    customer = models.ForeignKey(Customer, on_delete=models.CASCADE, related_name="bookings",)
    room = models.ForeignKey(Room,on_delete=models.CASCADE, related_name="bookings",)
    booking_date = models.DateField()
    check_in = models.DateField()
    check_out = models.DateField()
