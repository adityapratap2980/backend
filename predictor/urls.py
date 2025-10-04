from django.urls import path
from .views import (
    train_model_view,
    predict_view,
    train_from_excel_view,
    create_case_view,
    list_cases_view,
    dashboard_summary_view,
    dashboard_recent_cases_view,
    ai_suggestions_view,
    ai_suggestions_stats_view,
)

urlpatterns = [
    path('train/', train_model_view, name='train_model'),
    path('train-excel/', train_from_excel_view, name='train_excel'),
    path('predict/', predict_view, name='predict'),
    path('cases/', list_cases_view, name='cases_list'),
    path('cases/create/', create_case_view, name='cases_create'),
    path('dashboard/summary/', dashboard_summary_view, name='dashboard_summary'),
    path('dashboard/recent/', dashboard_recent_cases_view, name='dashboard_recent'),
    path('ai/suggestions/', ai_suggestions_view, name='ai_suggestions'),
    path('ai/stats/', ai_suggestions_stats_view, name='ai_suggestions_stats'),
]


