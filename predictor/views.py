import json
from pathlib import Path
from typing import Dict, Any

from django.http import JsonResponse, HttpRequest
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.models import User
from .models import Case
import os
import urllib.request
import urllib.error

# Optional: lightweight model using scikit-learn if available
try:
    from sklearn.ensemble import RandomForestClassifier
    import joblib
except Exception:  # pragma: no cover
    RandomForestClassifier = None
    joblib = None


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / 'anemia_model.pkl'


FEATURE_ORDER = [
    'age', 'sex', 'breed_weight',
    'hb', 'pcv', 'tec', 'tlc', 'platelet', 'mcv', 'mchc', 'reticulocyte',
    'bun', 'creatinine', 'alt', 'ast', 'glucose'
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _derive_rule_based_outputs(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Derive clinical labels using rules aligned with the provided reference tables.

    - Hb-based severity (g/dL):
        < 4.3 → Very severe, 4.3–6.3 → Severe, 6.4–9.6 → Moderate, 9.7–12 → Mild, else None
    - Morphology from MCV (fL) and MCHC (g/dL):
        MCV bands: <60 Microcytic, 60–77 Normocytic, >77 Macrocytic
        MCHC bands: <32 Hypochromic, 32–36 Normochromic, >36 Hyperchromic
    - Regeneration from reticulocyte percent: >1% → Regenerative; otherwise Non-regenerative
    - Regeneration degree from absolute reticulocyte count (per µL) if provided.
    """

    mcv = _safe_float(payload.get('mcv'))
    mchc = _safe_float(payload.get('mchc'))
    hb = _safe_float(payload.get('hb'))

    # Severity strictly from Hb per table
    if hb < 4.3:
        severity = 'Very severe'
    elif hb < 6.4:
        severity = 'Severe'
    elif hb < 9.7:
        severity = 'Moderate'
    elif hb <= 12.0:
        severity = 'Mild'
    else:
        severity = 'None'

    # Morphology from MCV/MCHC per table (thresholds at 60 and 77; 32–36 for normochromic)
    if mcv < 60:
        size = 'Microcytic'
    elif mcv > 77:
        size = 'Macrocytic'
    else:
        size = 'Normocytic'

    if mchc < 32:
        chromia = 'Hypochromic'
    elif mchc <= 36:
        chromia = 'Normochromic'
    else:
        chromia = 'Hyperchromic'

    anemia_type = f"{size}, {chromia}"

    # Regeneration from reticulocyte percentage (>1%).
    # Prefer explicit 'reticulocyte_percent'; otherwise, if 'reticulocyte' seems <= 100, treat as percent.
    retic_percent = None
    if payload.get('reticulocyte_percent') is not None:
        retic_percent = _safe_float(payload.get('reticulocyte_percent'))
    else:
        r = _safe_float(payload.get('reticulocyte'))
        retic_percent = r if r <= 100 else None

    regeneration = None
    if retic_percent is not None:
        regeneration = 'Regenerative' if retic_percent > 1.0 else 'Non-regenerative'
    else:
        # Fallback: unknown percent
        regeneration = 'Unknown'

    # Regeneration degree from absolute reticulocyte count (per µL) when available
    retic_abs = None
    for k in ('reticulocyte_absolute', 'reticulocyte_abs', 'reticulocyte_count'):
        if k in payload and payload.get(k) is not None:
            retic_abs = _safe_float(payload.get(k))
            break
    regeneration_degree = None
    if retic_abs is not None:
        if retic_abs <= 60000:
            regeneration_degree = 'Normal Regeneration'
        elif retic_abs <= 150000:
            regeneration_degree = 'Mild Regeneration'
        elif retic_abs <= 300000:
            regeneration_degree = 'Moderate Regeneration'
        elif retic_abs <= 500000:
            regeneration_degree = 'Marked Regeneration'
        else:
            regeneration_degree = 'Marked Regeneration'

    # Simple prognosis heuristic incorporating severity and regeneration
    if severity in ('Very severe', 'Severe') and regeneration != 'Regenerative':
        prognosis = 'Poor'
    elif severity in ('Moderate', 'Severe', 'Very severe'):
        prognosis = 'Guarded'
    else:
        prognosis = 'Good'

    result = {
        'severity': severity,
        'anemia_type': anemia_type,
        'regeneration': regeneration,
        'prognosis': prognosis,
    }
    if regeneration_degree is not None:
        result['regeneration_degree'] = regeneration_degree
    return result


def _extract_features(payload: Dict[str, Any]):
    # Encode simple categorical: sex (male=1, female=0)
    sex_raw = str(payload.get('sex', '')).lower()
    sex = 1.0 if sex_raw in ('male', 'm') else 0.0

    # Breed weight proxy from body weight
    breed_weight = _safe_float(payload.get('body_weight'))

    return [
        _safe_float(payload.get('age')),
        sex,
        breed_weight,
        _safe_float(payload.get('hb')),
        _safe_float(payload.get('pcv')),
        _safe_float(payload.get('tec')),
        _safe_float(payload.get('tlc')),
        _safe_float(payload.get('platelet')),
        _safe_float(payload.get('mcv')),
        _safe_float(payload.get('mchc')),
        _safe_float(payload.get('reticulocyte')),
        _safe_float(payload.get('bun')),
        _safe_float(payload.get('creatinine')),
        _safe_float(payload.get('alt')),
        _safe_float(payload.get('ast')),
        _safe_float(payload.get('glucose')),
    ]


def _corsify(resp: JsonResponse) -> JsonResponse:
    resp["Access-Control-Allow-Origin"] = "*"
    resp["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    resp["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp["Access-Control-Max-Age"] = "86400"
    return resp


@csrf_exempt
def train_model_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    # For demo: if user provides dataset in JSON, train; otherwise synthesize
    try:
        body = json.loads(request.body or '{}')
    except Exception:
        body = {}

    dataset = body.get('data')
    X, y = [], []

    if isinstance(dataset, list) and dataset:
        for row in dataset:
            X.append(_extract_features(row))
            # Target: anemia present (1) vs not (0) based on severity threshold
            rb = _derive_rule_based_outputs(row)
            y.append(1 if rb['severity'] in ('Mild', 'Moderate', 'Severe') else 0)
    else:
        # synthesize simple data when none provided
        import random
        for _ in range(1000):
            sample = {
                'age': random.uniform(0.5, 14.0),
                'sex': random.choice(['male', 'female']),
                'body_weight': random.uniform(1.5, 45.0),
                'hb': random.uniform(5, 18),
                'pcv': random.uniform(15, 55),
                'tec': random.uniform(3, 9),
                'tlc': random.uniform(4, 20),
                'platelet': random.uniform(80, 600),
                'mcv': random.uniform(55, 85),
                'mchc': random.uniform(28, 38),
                'reticulocyte': random.uniform(5, 120),
                'bun': random.uniform(5, 50),
                'creatinine': random.uniform(0.3, 2.5),
                'alt': random.uniform(10, 200),
                'ast': random.uniform(10, 200),
                'glucose': random.uniform(50, 150),
            }
            X.append(_extract_features(sample))
            rb = _derive_rule_based_outputs(sample)
            y.append(1 if rb['severity'] in ('Mild', 'Moderate', 'Severe') else 0)

    if RandomForestClassifier is None:
        # Persist a placeholder so predict can proceed with rules
        MODEL_PATH.write_text('no-ml')
        return _corsify(JsonResponse({'status': 'ok', 'trained': False, 'reason': 'sklearn not available'}))

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    if joblib is not None:
        joblib.dump(model, MODEL_PATH)
        saved = True
    else:
        saved = False
    return _corsify(JsonResponse({'status': 'ok', 'trained': True, 'saved': saved}))


@csrf_exempt
def predict_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    try:
        payload = json.loads(request.body or '{}')
    except Exception:
        return JsonResponse({'detail': 'Invalid JSON'}, status=400)

    # Rule-based outputs required by spec
    derived = _derive_rule_based_outputs(payload)

    # Model probability if available
    prob = None
    if MODEL_PATH.exists() and joblib is not None and RandomForestClassifier is not None:
        try:
            model = joblib.load(MODEL_PATH)
            features = _extract_features(payload)
            prob = float(model.predict_proba([features])[0][1])
        except Exception:
            prob = None

    # Fallback probability from severity
    if prob is None:
        sev = derived['severity']
        prob = 0.1 if sev == 'None' else 0.4 if sev == 'Mild' else 0.7 if sev == 'Moderate' else 0.9

    response = {
        'probability': prob,
        **derived,
    }

    # Simple echo of normalized lab values for charting
    response['lab_parameters'] = {
        'hb': _safe_float(payload.get('hb')),
        'pcv': _safe_float(payload.get('pcv')),
        'tec': _safe_float(payload.get('tec')),
        'tlc': _safe_float(payload.get('tlc')),
        'platelet': _safe_float(payload.get('platelet')),
        'mcv': _safe_float(payload.get('mcv')),
        'mchc': _safe_float(payload.get('mchc')),
        'reticulocyte': _safe_float(payload.get('reticulocyte')),
        'bun': _safe_float(payload.get('bun')),
        'creatinine': _safe_float(payload.get('creatinine')),
        'alt': _safe_float(payload.get('alt')),
        'ast': _safe_float(payload.get('ast')),
        'glucose': _safe_float(payload.get('glucose')),
    }

    # Minimal CORS for local dev
    return _corsify(JsonResponse(response))


@csrf_exempt
def train_from_excel_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    # Expect a multipart/form-data upload with file field name 'file'
    try:
        upload = request.FILES.get('file')
        if upload is None:
            return _corsify(JsonResponse({'detail': 'No file uploaded under field "file"'}, status=400))
    except Exception:
        return _corsify(JsonResponse({'detail': 'Invalid upload'}, status=400))

    # Lazy import pandas to avoid hard dependency if unused
    try:
        import pandas as pd
    except Exception as e:
        return _corsify(JsonResponse({'detail': 'pandas required for Excel training', 'error': str(e)}, status=500))

    try:
        df = pd.read_excel(upload)
    except Exception:
        try:
            # try CSV if user actually sent csv
            df = pd.read_csv(upload)
        except Exception as e:
            return _corsify(JsonResponse({'detail': 'Failed to read Excel/CSV', 'error': str(e)}, status=400))

    # Optional user-provided mapping overrides
    import json as _json
    user_map = None
    try:
        # allow either 'column_map' or 'mapping' fields in form
        raw_map = request.POST.get('column_map') or request.POST.get('mapping')
        if raw_map:
            user_map = _json.loads(raw_map)
            if not isinstance(user_map, dict):
                user_map = None
    except Exception:
        user_map = None

    # Normalize columns: accept common aliases (updated to match provided sheet)
    col_map = {
        'age': ['age', 'Age'],
        'sex': ['sex', 'Sex', 'gender', 'Gender'],
        'body_weight': ['body_weight', 'weight', 'Weight', 'Body Weight', 'BodyWeight', 'BW', 'Wt', 'Weight (kg)', 'Body Wt'],
        'hb': ['hb', 'Hb', 'HGB', 'Hemoglobin', 'hemoglobin', 'Haemoglobin', 'Haemoglobin (g/dL)', 'Hb (g/dL)', 'HGB (g/dL)'],
        'pcv': ['pcv', 'PCV', 'HCT', 'hematocrit', 'Hematocrit', 'PCV (%)', 'HCT (%)'],
        'tec': ['tec', 'RBC', 'rbc', 'TEC (millions per micrlitre)', 'TEC (millions per microlitre)'],
        'tlc': ['tlc', 'WBC', 'wbc', 'TLC (Thousand/µl)', 'TLC (Thousand/μl)'],
        'platelet': ['platelet', 'Platelets', 'PLT', 'Platelet Count', 'Platelets counts'],
        'mcv': ['mcv', 'MCV', 'MCV (fl)', 'MCV (fL)'],
        'mchc': ['mchc', 'MCHC', 'MCHC (g/dl)'],
        'reticulocyte': ['reticulocyte', 'Retic', 'Reticulocytes'],
        'bun': ['bun', 'BUN', 'BUN (mg/dl)'],
        'creatinine': ['creatinine', 'Creatinine', 'Creatinine (mg/dl)'],
        'alt': ['alt', 'ALT', 'SGPT', 'SGPT (ALT)'],
        'ast': ['ast', 'AST', 'SGOT', 'SGOT (AST)'],
        'glucose': ['glucose', 'Glucose', 'GLU'],
    }

    # Build a normalized index for fuzzy match
    import re
    def norm(s: str) -> str:
        s = str(s).lower()
        s = re.sub(r"\s+", "", s)
        s = s.replace("(", "").replace(")", "").replace("/", "").replace("-", "").replace("_", "")
        s = s.replace("%", "").replace("mgdl", "").replace("gdl", "").replace("fl", "")
        s = s.replace("kuluL".lower(), "")
        return s

    normalized_lookup = {norm(c): c for c in df.columns}

    def resolve(col_name: str):
        # user override has highest priority
        if user_map and col_name in user_map:
            override = user_map[col_name]
            if override in df.columns:
                return override
            # allow fuzzy on override too
            maybe = normalized_lookup.get(norm(override))
            if maybe:
                return maybe
        # try alias list exact
        for candidate in col_map[col_name]:
            if candidate in df.columns:
                return candidate
        # fuzzy: normalized matching over aliases
        for candidate in col_map[col_name]:
            maybe = normalized_lookup.get(norm(candidate))
            if maybe:
                return maybe
        return None

    missing = []
    resolved = {}
    for key in col_map.keys():
        name = resolve(key)
        if not name:
            missing.append(key)
        else:
            resolved[key] = name

    # Proceed even if some optional features are missing; fill with 0
    # body_weight is optional for your sheet (no weight column)
    required_min = ['age', 'sex', 'hb', 'pcv', 'mcv', 'mchc']
    really_missing = [k for k in required_min if k not in resolved]
    if really_missing:
        return _corsify(JsonResponse({'detail': 'Missing required columns', 'missing': really_missing}, status=400))

    X, y = [], []
    # Age normalizer to convert ranges/phrases to numbers
    def _parse_age_to_float(v):
        try:
            return float(v)
        except Exception:
            s = str(v).lower().strip()
            if 'to' in s:
                try:
                    parts = s.replace('years', '').replace('year', '').split('to')
                    a = float(parts[0].strip())
                    b = float(parts[1].strip())
                    return (a + b) / 2.0
                except Exception:
                    return 0.0
            if 'more than' in s:
                try:
                    n = float(s.replace('more than', '').strip())
                    return n + 0.5
                except Exception:
                    return 0.0
            if s.endswith('+'):
                try:
                    return float(s[:-1]) + 0.5
                except Exception:
                    return 0.0
            return 0.0

    for _, row in df.iterrows():
        sample = {k: row.get(resolved[k]) if k in resolved else 0 for k in col_map.keys()}
        # fix age field
        if 'age' in resolved:
            sample['age'] = _parse_age_to_float(row.get(resolved['age']))
        X.append(_extract_features(sample))
        rb = _derive_rule_based_outputs(sample)
        y.append(1 if rb['severity'] in ('Mild', 'Moderate', 'Severe') else 0)

    if RandomForestClassifier is None:
        MODEL_PATH.write_text('no-ml')
        return _corsify(JsonResponse({'status': 'ok', 'trained': False, 'reason': 'sklearn not available'}))

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    saved = False
    if joblib is not None:
        joblib.dump(model, MODEL_PATH)
        saved = True

    return _corsify(JsonResponse({'status': 'ok', 'trained': True, 'saved': saved, 'samples': len(X)}))


@csrf_exempt
def create_case_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    # Auth via Bearer token from authapi
    from authapi.views import _verify_token  # local import to avoid cycle
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    try:
        user = User.objects.get(id=user_id)
    except User.DoesNotExist:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    try:
        body = json.loads(request.body or '{}')
    except Exception:
        body = {}

    case = Case.objects.create(
        user=user,
        patient_name=body.get('patientName', ''),
        species=body.get('species', ''),
        breed=body.get('breed', ''),
        age=float(body.get('age') or 0),
        weight=float(body.get('weight') or 0),
        gender=body.get('gender', ''),
        symptoms=body.get('symptoms', ''),
        lab_values=body.get('labValues', {}),
        severity=body.get('severity', ''),
        anemia_type=body.get('anemia_type', ''),
        regeneration=body.get('regeneration', ''),
        prognosis=body.get('prognosis', ''),
        probability=(float(body.get('probability') or 0) / 100.0 if float(body.get('probability') or 0) > 1 else float(body.get('probability') or 0)),
        risk_level=body.get('riskLevel', ''),
    )
    return _corsify(JsonResponse({'status': 'ok', 'id': case.id}))


@csrf_exempt
def list_cases_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'GET':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    from authapi.views import _verify_token
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    cases = Case.objects.filter(user_id=user_id).order_by('-created_at')[:200]
    data = []
    for c in cases:
        data.append({
            'id': c.id,
            'patientName': c.patient_name,
            'species': c.species,
            'breed': c.breed,
            'age': c.age,
            'weight': c.weight,
            'gender': c.gender,
            'symptoms': c.symptoms,
            'labValues': c.lab_values,
            'severity': c.severity,
            'anemia_type': c.anemia_type,
            'regeneration': c.regeneration,
            'prognosis': c.prognosis,
            'probability': c.probability,
            'riskLevel': c.risk_level,
            'createdAt': c.created_at.isoformat(),
        })

    return _corsify(JsonResponse({'results': data}))


# Dashboard endpoints
@csrf_exempt
def dashboard_summary_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'GET':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    from authapi.views import _verify_token
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    # Compute simple metrics for the user's cases
    from django.utils import timezone
    from django.db.models import Count

    now = timezone.now()
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    qs = Case.objects.filter(user_id=user_id)
    total_cases = qs.count()
    predictions_today = qs.filter(created_at__gte=start_of_day).count()
    # Treat unique patient names as active patients proxy
    active_patients = qs.values('patient_name').distinct().count()

    # Provide a basic "accuracy" proxy: share of cases with prognosis == 'Good'
    good_count = qs.filter(prognosis='Good').count()
    accuracy_rate = (good_count / total_cases) if total_cases > 0 else 0.0

    data = {
        'totalCases': total_cases,
        'predictionsToday': predictions_today,
        'activePatients': active_patients,
        'accuracyRate': accuracy_rate,  # 0..1
        # Optionally, changes; for now neutral zeros
        'changes': {
            'totalCases': 0.0,
            'predictionsToday': 0.0,
            'accuracyRate': 0.0,
            'activePatients': 0.0,
        }
    }

    return _corsify(JsonResponse(data))


@csrf_exempt
def dashboard_recent_cases_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'GET':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    from authapi.views import _verify_token
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    cases = Case.objects.filter(user_id=user_id).order_by('-created_at')[:10]

    def map_prediction(risk_level: str) -> str:
        rl = (risk_level or '').lower()
        if rl.startswith('high'):
            return 'High Risk'
        if rl.startswith('medium') or rl.startswith('moderate'):
            return 'Medium Risk'
        if rl.startswith('low'):
            return 'Low Risk'
        return 'Low Risk'

    results = []
    for c in cases:
        results.append({
            'id': str(c.id),
            'patientName': c.patient_name,
            'species': c.species,
            'breed': c.breed,
            'prediction': map_prediction(c.risk_level),
            'confidence': int(round((c.probability or 0.0) * 100)),
            'date': c.created_at.date().isoformat(),
            'status': 'pending',
        })

    return _corsify(JsonResponse({'results': results}))


@csrf_exempt
def ai_suggestions_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'POST':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    from authapi.views import _verify_token
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    try:
        body = json.loads(request.body or '{}')
    except Exception:
        body = {}

    prediction = body.get('prediction') or {}
    patient = body.get('patient') or {}

    prompt = (
        "You are a veterinary AI assistant. Given the following anemia prediction and lab parameters, "
        "provide up to 5 concise, actionable clinical suggestions across diagnostic, treatment, monitoring, "
        "and preventive categories. Each suggestion must include: type (diagnostic|treatment|monitoring|preventive), "
        "priority (high|medium|low), title, description, reasoning, confidence (0-100), timeframe, and relatedFactors (list).\n\n"
        f"Patient: species={patient.get('species','')}, age={patient.get('age','')}, riskLevel={patient.get('riskLevel','')}\n"
        f"Prediction: probability={prediction.get('probability')}, severity={prediction.get('severity')}, "
        f"type={prediction.get('anemia_type')}, regeneration={prediction.get('regeneration')}, prognosis={prediction.get('prognosis')}\n"
        f"Lab: {json.dumps(prediction.get('lab_parameters') or {}, ensure_ascii=False)}\n\n"
        "Return STRICT JSON with key 'suggestions' as an array of objects having the exact fields: "
        "id (string), type, priority, title, description, reasoning, confidence (number), timeframe (string), relatedFactors (string[])."
    )

    gemini_api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY') or 'AIzaSyB1NgN5XtI5w-VkyvMvu-QjD5QOdvdZdmc'
    if not gemini_api_key:
        return _corsify(JsonResponse({'detail': 'Gemini API key not configured'}, status=500))

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    req = urllib.request.Request(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
        data=json.dumps(payload).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'X-goog-api-key': gemini_api_key,
        },
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode('utf-8')
            data = json.loads(raw)
    except urllib.error.HTTPError as e:
        try:
            err = e.read().decode('utf-8')
        except Exception:
            err = str(e)
        return _corsify(JsonResponse({'detail': 'Gemini error', 'error': err}, status=502))
    except Exception as e:
        return _corsify(JsonResponse({'detail': 'Gemini request failed', 'error': str(e)}, status=502))

    suggestions = []
    try:
        candidates = (data.get('candidates') or [])
        if candidates:
            parts = ((candidates[0].get('content') or {}).get('parts') or [])
            text = '\n'.join([p.get('text', '') for p in parts])
            import re
            match = re.search(r"\{[\s\S]*\}", text)
            obj = json.loads(match.group(0)) if match else json.loads(text)
            suggestions = obj.get('suggestions') or []
    except Exception:
        suggestions = []

    normalized = []
    for i, s in enumerate(suggestions[:5]):
        normalized.append({
            'id': str(s.get('id') or f"{i+1}"),
            'type': s.get('type', 'diagnostic'),
            'priority': s.get('priority', 'medium'),
            'title': s.get('title', 'Suggested Action'),
            'description': s.get('description', ''),
            'reasoning': s.get('reasoning', ''),
            'confidence': int(s.get('confidence') or 80),
            'timeframe': s.get('timeframe', 'Within 1 week'),
            'relatedFactors': s.get('relatedFactors', []),
        })

    return _corsify(JsonResponse({'suggestions': normalized}))


@csrf_exempt
def ai_suggestions_stats_view(request: HttpRequest):
    if request.method == 'OPTIONS':
        return _corsify(JsonResponse({}, status=200))
    if request.method != 'GET':
        return _corsify(JsonResponse({'detail': 'Method not allowed'}, status=405))

    from authapi.views import _verify_token
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))
    user_id = _verify_token(auth.split(' ', 1)[1])
    if not user_id:
        return _corsify(JsonResponse({'detail': 'unauthorized'}, status=401))

    qs = Case.objects.filter(user_id=user_id)
    total = qs.count()
    high = qs.filter(risk_level__iexact='High').count()
    # naive: implemented = completed cases count (placeholder)
    implemented = qs.count() // 2
    # proxy accuracy: share Good prognosis
    good = qs.filter(prognosis='Good').count()
    avg_accuracy = (good / total) * 100.0 if total else 0.0

    return _corsify(JsonResponse({
        'totalSuggestions': total,
        'highPriority': high,
        'implemented': implemented,
        'avgAccuracy': avg_accuracy,
    }))
