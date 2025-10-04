from django.db import models
from django.contrib.auth.models import User


class Case(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='cases')
    patient_name = models.CharField(max_length=255)
    species = models.CharField(max_length=64, blank=True, default='')
    breed = models.CharField(max_length=128, blank=True, default='')
    age = models.FloatField(default=0)
    weight = models.FloatField(default=0)
    gender = models.CharField(max_length=64, blank=True, default='')
    symptoms = models.TextField(blank=True, default='')

    lab_values = models.JSONField(default=dict)

    severity = models.CharField(max_length=32)
    anemia_type = models.CharField(max_length=64)
    regeneration = models.CharField(max_length=32)
    prognosis = models.CharField(max_length=32)
    probability = models.FloatField(default=0)
    risk_level = models.CharField(max_length=16)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:  # pragma: no cover
        return f"Case({self.patient_name}, user={self.user_id})"


