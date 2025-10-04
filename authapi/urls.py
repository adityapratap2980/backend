from django.urls import path
from .views import register_view, login_view, me_view, profile_update_view

urlpatterns = [
    path('register/', register_view, name='auth_register'),
    path('login/', login_view, name='auth_login'),
    path('me/', me_view, name='auth_me'),
    path('profile/', profile_update_view, name='auth_profile_update'),
]


