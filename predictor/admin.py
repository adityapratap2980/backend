from django.contrib import admin
from .models import Case


@admin.register(Case)
class CaseAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "patient_name", "severity", "risk_level", "created_at")
    search_fields = ("patient_name", "user__username", "user__email")


