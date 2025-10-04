from django.contrib import admin
from .models import UserProfile


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "role", "clinic_id", "created_at")
    search_fields = ("user__username", "user__email", "clinic_id")


