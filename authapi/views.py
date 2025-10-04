import json
import hmac
import hashlib
import base64
from datetime import datetime, timedelta
from django.db import OperationalError

from django.contrib.auth.models import User
from django.contrib.auth import authenticate
from django.http import JsonResponse, HttpRequest
from django.views.decorators.csrf import csrf_exempt
from .models import UserProfile

# Simple HMAC token (not JWT). For production, use django-rest-framework-simplejwt.
import os
SECRET = os.environ.get('AUTH_SECRET', 'anemia-auth-secret').encode()


def _make_token(user_id: int, minutes: int = 60 * 24) -> str:
    exp = int((datetime.utcnow() + timedelta(minutes=minutes)).timestamp())
    payload = f"{user_id}.{exp}".encode()
    sig = hmac.new(SECRET, payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(payload + b"." + sig).decode()


def _verify_token(token: str):
    try:
        # Add padding if missing for urlsafe base64 tokens
        padded = token + "=" * ((4 - len(token) % 4) % 4)
        raw = base64.urlsafe_b64decode(padded.encode())
        parts = raw.split(b".")
        if len(parts) != 3:
            return None
        user_id = int(parts[0].decode())
        exp = int(parts[1].decode())
        sig = parts[2]
        expected = hmac.new(SECRET, parts[0] + b"." + parts[1], hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            return None
        if datetime.utcnow().timestamp() > exp:
            return None
        return user_id
    except Exception:
        return None


def _corsify(resp: JsonResponse) -> JsonResponse:
    resp["Access-Control-Allow-Origin"] = "*"
    resp["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    resp["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp["Access-Control-Max-Age"] = "86400"
    return resp


@csrf_exempt
def register_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))
    try:
        body = json.loads(request.body or '{}')
    except Exception:
        body = {}
    email = body.get('email', '')
    password = body.get('password', '')
    first = body.get('firstName', '')
    last = body.get('lastName', '')
    if not email or not password:
        return _corsify(JsonResponse({'detail': 'email and password required'}, status=400))
    username = email.lower()
    if User.objects.filter(username=username).exists():
        return _corsify(JsonResponse({'detail': 'user already exists'}, status=409))
    user = User.objects.create_user(username=username, email=email, password=password, first_name=first, last_name=last)
    # optional profile fields
    role = body.get('role', '')
    clinic_id = body.get('clinicId', '')
    UserProfile.objects.create(user=user, role=role or '', clinic_id=clinic_id or '')
    token = _make_token(user.id)
    return _corsify(JsonResponse({'status': 'ok', 'token': token}))


@csrf_exempt
def login_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))
    try:
        body = json.loads(request.body or '{}')
    except Exception:
        body = {}
    email = body.get('email', '')
    password = body.get('password', '')
    user = authenticate(username=email.lower(), password=password)
    if not user:
        return _corsify(JsonResponse({'detail': 'invalid credentials'}, status=401))
    token = _make_token(user.id)
    return _corsify(JsonResponse({'status': 'ok', 'token': token}))


@csrf_exempt
def me_view(request: HttpRequest):
    try:
        if request.method == 'OPTIONS':
            return _corsify(JsonResponse({}, status=200))
        if request.method != 'GET':
            return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))
        
        auth = request.headers.get('Authorization', '')
        if not auth.startswith('Bearer '):
            return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
        
        token = auth.split(' ', 1)[1]
        user_id = _verify_token(token)
        if not user_id:
            return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
        
        try:
            user = User.objects.get(id=user_id)
        except User.DoesNotExist:
            return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
        
        # Get or create user profile, tolerate missing table during early setup
        try:
            try:
                prof = user.profile
            except UserProfile.DoesNotExist:
                prof = UserProfile.objects.create(user=user, role='', clinic_id='')
        except OperationalError:
            # Profile table not migrated yet; return minimal user info
            prof = None
        
        return _corsify(JsonResponse({
            'id': user.id,
            'email': user.email,
            'firstName': user.first_name,
            'lastName': user.last_name,
            'role': (prof.role if prof else ''),
            'clinicId': (prof.clinic_id if prof else ''),
        }))
    except Exception as e:
        print(f"Error in me_view: {str(e)}")
        return _corsify(JsonResponse({'detail': f'Internal server error: {str(e)}'}, status=500))

@csrf_exempt
def profile_update_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'PUT':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))
    
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    token = auth.split(' ', 1)[1]
    user_id = _verify_token(token)
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    
    try:
        user = User.objects.get(id=user_id)
    except User.DoesNotExist:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    
    try:
        body = json.loads(request.body or '{}')
    except Exception:
        return _corsify(JsonResponse({'detail': 'Invalid JSON'}, status=400))
    
    # Update user fields
    if 'firstName' in body:
        user.first_name = body['firstName']
    if 'lastName' in body:
        user.last_name = body['lastName']
    if 'email' in body:
        user.email = body['email']
    
    user.save()
    
    # Update or create profile
    prof, created = UserProfile.objects.get_or_create(user=user)
    if 'role' in body:
        prof.role = body['role']
    if 'clinicId' in body:
        prof.clinic_id = body['clinicId']
    prof.save()
    
    return _corsify(JsonResponse({
        'status': 'ok',
        'message': 'Profile updated successfully',
        'user': {
            'id': user.id,
            'email': user.email,
            'firstName': user.first_name,
            'lastName': user.last_name,
            'role': prof.role,
            'clinicId': prof.clinic_id,
        }
    }))


