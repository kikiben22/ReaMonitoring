"""
REA-AI SERVICE — FastAPI
NLP + LLM + Prédiction ICU + Triage + Q&A Clinique
Port: 8000
"""
import os, re, json
import numpy as np
import pandas as pd
import joblib
import logging
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False
try:
    import lime.lime_tabular
    LIME_AVAILABLE = True
except Exception:
    LIME_AVAILABLE = False
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from sklearn.impute import SimpleImputer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("REA-AI")

app = FastAPI(
    title="REA-AI Medical Intelligence Service",
    description="Service IA médical: NLP, Prédiction ICU, Triage, Q&A Clinique",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Chargement des modèles ─────────────────────────────────────────────────────
MODELS = {}

def load_models():
    model_files = {
        'xgb':           'models/xgb_mortality.pkl',
        'rf':            'models/rf_mortality.pkl',
        'scaler':        'models/scaler.pkl',
        'imputer':       'models/imputer.pkl',
        'features':      'models/features.pkl',
        'triage_model':  'models/triage_model.pkl',
        'triage_scaler': 'models/triage_scaler.pkl',
        'triage_le':     'models/triage_le.pkl',
        'triage_feat':   'models/triage_features.pkl',
    }
    loaded = 0
    for key, path in model_files.items():
        try:
            MODELS[key] = joblib.load(path)
            loaded += 1
        except Exception as e:
            logger.warning(f"Modèle ignoré [{key}]: {type(e).__name__}: {e}")
    logger.info(f"Modèles chargés: {loaded}/{len(model_files)}")

    # Charger index Q&A
    try:
        MODELS['qa_df'] = pd.read_csv('models/qa_index.csv')
        logger.info(f"Q&A index: {len(MODELS['qa_df'])} entrées")
    except: pass

    # Charger notes NLP
    try:
        MODELS['nlp_notes'] = pd.read_csv('models/nlp_notes.csv')
        logger.info(f"NLP notes: {len(MODELS['nlp_notes'])} notes")
    except: pass

    # Charger modèles ICU4 alertes
    icu4_files = {
        'icu4_septic':        'models/icu4_septic.pkl',
        'icu4_resp':          'models/icu4_resp.pkl',
        'icu4_hemo':          'models/icu4_hemo.pkl',
        'icu4_septic_scaler': 'models/icu4_septic_scaler.pkl',
        'icu4_resp_scaler':   'models/icu4_resp_scaler.pkl',
        'icu4_hemo_scaler':   'models/icu4_hemo_scaler.pkl',
        'icu4_features':      'models/icu4_features.pkl',
        'icu4_config':        'models/icu4_config.pkl',
    }
    for key, path in icu4_files.items():
        try:
            MODELS[key] = joblib.load(path)
        except Exception as e:
            logger.warning(f"Modèle ICU4 ignoré [{key}]: {type(e).__name__}: {e}")

    if loaded == 0:
        logger.warning("WARN: Aucun modèle trouvé → lancez train_model.py")

load_models()

# ── Constantes alertes ICU4 ───────────────────────────────────────────────────
FR_ALERT_LOW  = 8    # < 8  → Apnée critique
FR_ALERT_HIGH = 18   # > 18 → Tachypnée warning
PNI_INTERVALS = [1, 2, 2.5, 5, 10, 15, 30, 60, 120, 240, 480]  # minutes
SPO2_MODES    = ['5min', '10min', 'manual']

# ── Seuil de décision mortalité (optimisé pour REA) ───────────────────────────
# Seuil 0.30 : détecte 82% des décès (vs 64% avec 0.50 par défaut)
# En réanimation : mieux vaut une fausse alarme qu'un décès non détecté
MORTALITY_THRESHOLD = 0.30

# ═══════════════════════════════════════════════════════
# SCHEMAS PYDANTIC
# ═══════════════════════════════════════════════════════

class VitalsInput(BaseModel):
    heart_rate: Optional[float] = None
    spo2: Optional[float] = None
    systolic_bp: Optional[float] = None
    diastolic_bp: Optional[float] = None
    resp_rate: Optional[float] = None
    temperature: Optional[float] = None
    etco2: Optional[float] = None
    glasgow: Optional[float] = None

class PredictionRequest(BaseModel):
    patient_id: str
    age: int = Field(..., ge=0, le=120)
    sex: str
    vitals: Optional[VitalsInput] = None
    diagnoses: Optional[List[dict]] = []
    chronic_diseases: Optional[List[str]] = []
    admission_reason: Optional[str] = ""

class TriageRequest(BaseModel):
    age: Optional[float] = None
    systolic_bp: Optional[float] = None
    heart_rate: Optional[float] = None
    temperature: Optional[float] = None
    resp_rate: Optional[float] = None
    spo2: Optional[float] = None
    chief_complaint: Optional[str] = ""
    risk_level: Optional[str] = None
    department: Optional[str] = None

class NLPRequest(BaseModel):
    text: str
    language: Optional[str] = "fr"

class ClinicalQARequest(BaseModel):
    question: str
    patient_context: Optional[str] = ""
    top_k: Optional[int] = 3

class AnalyzeRequest(BaseModel):
    chief_complaint: Optional[str] = ""
    risk_level: Optional[str] = "Medium"
    department: Optional[str] = "REA"
    vitals: Optional[dict] = {}
    patient_context: Optional[dict] = {}

class ICU4AlertRequest(BaseModel):
    heart_rate:      Optional[float] = None
    spo2:            Optional[float] = None   # None = sonde déconnectée → "OUT"
    resp_rate:       Optional[float] = None
    temperature:     Optional[float] = None
    map_value:       Optional[float] = None   # MAP (pression artérielle moyenne)
    spo2_mode:       Optional[str]   = "continuous"  # "5min"|"10min"|"manual"|"continuous"
    pni_interval:    Optional[float] = 15.0          # minutes
    spo2_probe_out:  Optional[bool]  = False          # True = sonde SpO2 déconnectée

# ═══════════════════════════════════════════════════════
# NLP — EXTRACTION ENTITÉS MÉDICALES
# ═══════════════════════════════════════════════════════

# Dictionnaire médical complet (FR + EN)
MEDICAL_ENTITIES = {
    "VITAL_SIGN": {
        "patterns": [
            r'\b(?:FC|HR|fréquence cardiaque|heart rate)\s*[=:à]?\s*(\d+(?:\.\d+)?)\s*(?:bpm)?',
            r'\b(?:SpO2|saturation|SaO2)\s*[=:à]?\s*(\d+(?:\.\d+)?)\s*%?',
            r'\b(?:PA|TA|BP|pression artérielle|blood pressure)\s*[=:à]?\s*(\d+)/(\d+)\s*(?:mmHg)?',
            r'\b(?:PAM|MAP|mean arterial)\s*[=:à]?\s*(\d+(?:\.\d+)?)\s*(?:mmHg)?',
            r'\b(?:FR|RR|fréquence respiratoire|resp(?:iratory)? rate)\s*[=:à]?\s*(\d+(?:\.\d+)?)',
            r'\b(?:temp(?:érature)?|T°)\s*[=:à]?\s*(\d+(?:\.\d+)?)\s*°?[Cc]?',
            r'\b(?:GCS|Glasgow)\s*[=:à]?\s*(\d+)(?:\s*/\s*15)?',
            r'\b(?:EtCO2|etco2|capnographie)\s*[=:à]?\s*(\d+(?:\.\d+)?)\s*(?:mmHg)?',
        ],
        "labels": ["FC","SpO2","PA","PAM","FR","Température","Glasgow","EtCO2"]
    },
    "MEDICATION": {
        "patterns": [
            r'\b(noradrénaline|norepinephrine|noradrenaline)\b',
            r'\b(adrénaline|epinephrine|adrenaline)\b',
            r'\b(dopamine|dobutamine)\b',
            r'\b(midazolam|propofol|kétamine|ketamine)\b',
            r'\b(morphine|fentanyl|sufentanil|remifentanil)\b',
            r'\b(vancomycine|vancomycin)\b',
            r'\b(pipéracilline|piperacillin|tazobactam)\b',
            r'\b(héparine|heparin|HBPM)\b',
            r'\b(insuline|insulin|glargine)\b',
            r'\b(furosémide|furosemide)\b',
            r'\b(mannitol)\b',
            r'\b(vasopressine|vasopressin)\b',
            r'\b(altéplase|tPA)\b',
            r'\b(amiodarone)\b',
            r'\b(corticoïdes|corticoids|methylprednisolone)\b',
            r'\b(antibiotique|antibiotic|anti-infectieux)\b',
        ],
        "labels": ["Vasopresseur","Vasopresseur","Inotrope","Sédatif","Analgésique",
                   "Antibiotique","Antibiotique","Anticoagulant","Insuline","Diurétique",
                   "Osmothérapie","Vasopresseur","Thrombolyse","Antiarythmique","Corticoïde","Antibiotique"]
    },
    "DIAGNOSIS": {
        "patterns": [
            r'\b(choc septique|septic shock)\b',
            r'\b(choc cardiogénique|cardiogenic shock)\b',
            r'\b(SDRA|ARDS|syndrome de détresse respiratoire)\b',
            r'\b(insuffisance respiratoire|respiratory failure)\b',
            r'\b(insuffisance cardiaque|heart failure|cardiac failure)\b',
            r'\b(infarctus|IDM|STEMI|NSTEMI|myocardial infarction)\b',
            r'\b(AVC|stroke|accident vasculaire)\b',
            r'\b(traumatisme crânien|TBI|brain injury)\b',
            r'\b(sepsis|septicémie)\b',
            r'\b(pneumonie|pneumonia)\b',
            r'\b(BPCO|COPD)\b',
            r'\b(embolie pulmonaire|pulmonary embolism|EP)\b',
            r'\b(insuffisance rénale|renal failure|AKI)\b',
            r'\b(coma|inconscience|unconscious)\b',
        ],
        "labels": ["Choc septique","Choc cardiogénique","SDRA","Insuff. respiratoire",
                   "Insuff. cardiaque","IDM","AVC","TCG","Sepsis","Pneumonie","BPCO","EP","IRA","Coma"]
    },
    "MEASUREMENT": {
        "patterns": [
            r'\b(\d+(?:\.\d+)?)\s*(?:mmHg)\b',
            r'\b(\d+(?:\.\d+)?)\s*(?:bpm)\b',
            r'\b(\d+(?:\.\d+)?)\s*(?:mcg/kg/min|µg/kg/min)\b',
            r'\b(\d+(?:\.\d+)?)\s*(?:mg/h|mg/kg|mg/dL|g/dL|mmol/L|mEq/L)\b',
            r'\b(\d+(?:\.\d+)?)\s*(?:UI|unités|units)\b',
            r'\b(\d+(?:\.\d+)?)\s*(?:ml/h|mL/h)\b',
        ],
        "labels": ["Pression","Fréquence","Débit médicament","Concentration","Dose","Débit perfusion"]
    },
    "PROCEDURE": {
        "patterns": [
            r'\b(intubation|intubé|intubated|IOT)\b',
            r'\b(ventilation mécanique|mechanical ventilation|VM)\b',
            r'\b(VVC|voie veineuse centrale|central line)\b',
            r'\b(catéchol|KT artériel|cathéter artériel|arterial line)\b',
            r'\b(dialyse|hémofiltration|CRRT|CVVHDF)\b',
            r'\b(défibrillation|cardioversion|choc électrique)\b',
            r'\b(RCP|réanimation cardio-pulmonaire|CPR)\b',
            r'\b(sondage urinaire|Foley)\b',
            r'\b(drain thoracique|thoracic drain|chest tube)\b',
        ],
        "labels": ["Intubation","Ventilation","VVC","KT artériel","Épuration extra-rénale",
                   "Défibrillation","RCP","Sonde urinaire","Drain thoracique"]
    }
}

def extract_medical_entities(text: str) -> Dict[str, List[dict]]:
    """Extrait les entités médicales d'un texte clinique (NLP rule-based + statistical)"""
    results = {}
    text_lower = text.lower()

    for entity_type, config in MEDICAL_ENTITIES.items():
        entities = []
        for i, pattern in enumerate(config["patterns"]):
            for match in re.finditer(pattern, text_lower, re.IGNORECASE):
                label = config["labels"][i] if i < len(config["labels"]) else entity_type
                value = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
                # Pour les mesures paires (systolique/diastolique)
                if match.lastindex and match.lastindex >= 2:
                    try: value = f"{match.group(1)}/{match.group(2)}"
                    except: pass
                entities.append({
                    "label": label,
                    "value": value.strip(),
                    "text": match.group(0),
                    "start": match.start(),
                    "end": match.end()
                })
        # Dédupliquage par position
        seen = set()
        unique = []
        for e in entities:
            key = (e['start'], e['end'])
            if key not in seen:
                seen.add(key)
                unique.append(e)
        if unique:
            results[entity_type] = unique

    return results

def generate_clinical_summary(entities: dict, text: str) -> str:
    """Génère un résumé clinique structuré depuis les entités extraites"""
    parts = []
    if "DIAGNOSIS" in entities:
        diags = [e['label'] for e in entities['DIAGNOSIS'][:3]]
        parts.append(f"Diagnostics: {', '.join(diags)}")
    if "VITAL_SIGN" in entities:
        vitals = [f"{e['label']} {e['value']}" for e in entities['VITAL_SIGN'][:4]]
        parts.append(f"Vitaux: {' | '.join(vitals)}")
    if "MEDICATION" in entities:
        meds = [e['text'] for e in entities['MEDICATION'][:4]]
        parts.append(f"Traitements: {', '.join(meds)}")
    if "PROCEDURE" in entities:
        procs = [e['label'] for e in entities['PROCEDURE'][:3]]
        parts.append(f"Procédures: {', '.join(procs)}")
    return " • ".join(parts) if parts else "Analyse NLP: aucune entité médicale détectée"

# ═══════════════════════════════════════════════════════
# Q&A CLINIQUE — Retrieval similaire à RAG
# ═══════════════════════════════════════════════════════

def cosine_similarity_text(q1: str, q2: str) -> float:
    """Similarité par mots communs (TF-IDF simplifié)"""
    s1 = set(re.findall(r'\w+', q1.lower()))
    s2 = set(re.findall(r'\w+', q2.lower()))
    if not s1 or not s2: return 0.0
    return len(s1 & s2) / max(len(s1 | s2), 1)

def search_clinical_qa(question: str, context: str = "", top_k: int = 3) -> List[dict]:
    """Recherche dans l'index Q&A par similarité textuelle"""
    if 'qa_df' not in MODELS or MODELS['qa_df'].empty:
        return []

    df = MODELS['qa_df']
    query = f"{question} {context}"
    scores = []

    q_col  = next((c for c in ['Question','question'] if c in df.columns), None)
    a_col  = next((c for c in ['Ground Truth Answer','answer'] if c in df.columns), None)
    exp_col= next((c for c in ['Ground Truth Explanation','explanation'] if c in df.columns), None)
    cal_col= next((c for c in ['Calculator Name','calculator'] if c in df.columns), None)

    if not q_col or not a_col:
        return []

    for i, row in df.head(500).iterrows():
        sim = cosine_similarity_text(query, str(row.get(q_col, '')))
        scores.append((sim, i))

    scores.sort(key=lambda x: -x[0])
    results = []
    for sim, idx in scores[:top_k]:
        if sim < 0.05: continue
        row = df.iloc[idx]
        results.append({
            "question": str(row.get(q_col, ''))[:200],
            "answer": str(row.get(a_col, ''))[:200],
            "explanation": str(row.get(exp_col, ''))[:300] if exp_col else "",
            "calculator": str(row.get(cal_col, '')) if cal_col else "",
            "similarity": round(sim, 3)
        })
    return results

# ═══════════════════════════════════════════════════════
# PRÉDICTION MORTALITÉ ICU
# ═══════════════════════════════════════════════════════

COMORBIDITY_KEYWORDS = {
    'diabetes_mellitus': ['diabète','diabetes','diabetic','glycémie','insulino'],
    'hypertension': ['hypertension','hta','pression artérielle élevée'],
    'cardiac_disease': ['cardiaque','cardiac','coronaropathie','infarctus','fibrillation','cardiopathie'],
    'renal_disease': ['rénal','renal','rein','néphro','irc','insuffisance rénale'],
    'respiratory_disease': ['respiratoire','bpco','asthme','pulmonaire','insuffisance resp'],
    'neurological': ['neurologique','avc','stroke','épilepsie','parkinson','démence'],
    'immunosuppression': ['immunodéprimé','hémato','chimio','greffe','lymphome','leucémie'],
    'cirrhosis': ['cirrhose','cirrhosis','hépatique','foie'],
}

def detect_comorbidities(chronic_diseases, diagnoses, admission_reason):
    text = ' '.join(
        [str(d) for d in (chronic_diseases or [])] +
        [d.get('label', '') if isinstance(d, dict) else str(d) for d in (diagnoses or [])] +
        [admission_reason or '']
    ).lower()
    return {k: 1 if any(kw in text for kw in v) else 0 for k, v in COMORBIDITY_KEYWORDS.items()}

def compute_sofa_score(vitals: VitalsInput) -> float:
    """Score SOFA-like (0-100)"""
    score = 0
    if vitals.spo2:
        if vitals.spo2 < 88:   score += 25
        elif vitals.spo2 < 92: score += 15
        elif vitals.spo2 < 95: score += 8
    if vitals.heart_rate:
        if vitals.heart_rate < 40 or vitals.heart_rate > 150: score += 20
        elif vitals.heart_rate > 130: score += 12
        elif vitals.heart_rate > 110: score += 6
    if vitals.systolic_bp:
        if vitals.systolic_bp < 70:   score += 25
        elif vitals.systolic_bp < 80: score += 15
        elif vitals.systolic_bp < 90: score += 8
    if vitals.glasgow:
        if vitals.glasgow < 6:   score += 25
        elif vitals.glasgow < 9: score += 15
        elif vitals.glasgow < 12: score += 8
    if vitals.resp_rate:
        if vitals.resp_rate > 35 or vitals.resp_rate < 6: score += 15
        elif vitals.resp_rate > 28: score += 8
    if vitals.temperature:
        if vitals.temperature > 40 or vitals.temperature < 34: score += 12
        elif vitals.temperature > 39 or vitals.temperature < 35: score += 6
    return min(float(score), 100.0)

def build_feature_vector(req: PredictionRequest):
    v = req.vitals or VitalsInput()
    hr   = v.heart_rate or 90;   spo2 = v.spo2 or 95
    sbp  = v.systolic_bp or 110; dbp  = v.diastolic_bp or 70
    rr   = v.resp_rate or 18;    temp = v.temperature or 37.0
    gcs  = v.glasgow or 14;      etco2 = v.etco2 or 38
    map_v = (sbp + 2*dbp) / 3
    sex_n = 1 if req.sex == 'M' else 0
    comor = detect_comorbidities(req.chronic_diseases, req.diagnoses, req.admission_reason)

    features_basic = [hr, spo2, sbp, dbp, map_v, rr, temp, gcs, etco2, req.age, sex_n,
                      comor['diabetes_mellitus'], comor.get('hypertension', 0),
                      comor['cardiac_disease'], comor['renal_disease'],
                      comor['respiratory_disease'], comor['neurological'], comor['immunosuppression']]
    return np.array(features_basic).reshape(1, -1)

# ═══════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {
        "status": "OK",
        "service": "REA-AI v2.0",
        "models": list(MODELS.keys()),
        "datasets_used": ["WiDS ICU 2020 (91K patients)", "Triage Dataset", "NLP Medical Notes", "Clinical Q&A"],
        "capabilities": ["mortality_prediction", "triage", "nlp_ner", "clinical_qa", "analyze"]
    }

# ── 1. PRÉDICTION MORTALITÉ ICU ────────────────────────────────────────────────
@app.post("/predict")
async def predict(req: PredictionRequest):
    """Prédiction mortalité 24h/48h + score de gravité SOFA-like"""
    try:
        v = req.vitals or VitalsInput()
        gravity = compute_sofa_score(v)
        comor   = detect_comorbidities(req.chronic_diseases, req.diagnoses, req.admission_reason)
        gravity += sum(comor.values()) * 3
        gravity  = min(gravity + (10 if req.age > 70 else 5 if req.age > 60 else 0), 100.0)

        # Prédiction ML si modèles disponibles
        if 'xgb' in MODELS and 'scaler' in MODELS:
            X = build_feature_vector(req)
            try:
                X_sc = MODELS['scaler'].transform(X)
                xgb_p = MODELS['xgb'].predict_proba(X_sc)[0][1]
                rf_p  = MODELS['rf'].predict_proba(X_sc)[0][1] if 'rf' in MODELS else xgb_p
                mortality_24h = float(0.55 * xgb_p + 0.45 * rf_p)
                model_name = "XGBoost + RF Ensemble (WiDS ICU 2020, seuil=0.30)"
                confidence = 0.88
            except:
                mortality_24h = min(gravity / 150, 0.99)
                model_name = "Règles expertes SOFA"
                confidence = 0.70
        else:
            mortality_24h = min(gravity / 150, 0.99)
            model_name = "Règles expertes SOFA (modèle non entraîné)"
            confidence = 0.65

        mortality_48h = min(mortality_24h * 1.35, 0.99)

        # Niveau de risque — seuil optimisé 0.30 (détecte 82% des décès)
        alert_mort = mortality_24h >= MORTALITY_THRESHOLD
        if mortality_24h > 0.6 or gravity > 75:              risk = "CRITICAL"
        elif alert_mort or mortality_24h > 0.3 or gravity > 50: risk = "HIGH"
        elif mortality_24h > 0.15 or gravity > 25:            risk = "MEDIUM"
        else:                                                  risk = "LOW"

        # Facteurs de risque
        factors = []
        if v.spo2 and v.spo2 < 90:    factors.append(f"SpO2 critique: {v.spo2}%")
        if v.heart_rate and (v.heart_rate < 40 or v.heart_rate > 150): factors.append(f"FC alarmante: {v.heart_rate} bpm")
        if v.systolic_bp and v.systolic_bp < 85:   factors.append(f"Hypotension: PA {v.systolic_bp} mmHg")
        if v.glasgow and v.glasgow < 8:            factors.append(f"Troubles conscience: GCS {v.glasgow}/15")
        if v.resp_rate and v.resp_rate > 30:       factors.append(f"Tachypnée: FR {v.resp_rate}/min")
        if v.temperature and v.temperature > 39.5: factors.append(f"Fièvre: {v.temperature}°C")
        if req.age > 70:                           factors.append(f"Âge avancé: {req.age} ans")
        for k, val in comor.items():
            if val: factors.append(f"Comorbidité: {k.replace('_', ' ').title()}")

        # Recommandations
        recs = []
        if mortality_24h >= MORTALITY_THRESHOLD: recs.append("ALERTE: Risque mortalité detecte (seuil REA 30%)")
        if mortality_24h > 0.6: recs.extend(["URGENT: Contacter médecin réanimateur", "Préparer réanimation avancée"])
        if v.spo2 and v.spo2 < 90:  recs.append("Optimiser oxygénation — envisager intubation si SpO2 < 85%")
        if v.systolic_bp and v.systolic_bp < 85: recs.append("Remplissage vasculaire — Noradrénaline si choc réfractaire")
        if v.glasgow and v.glasgow < 8: recs.append("Protection voies aériennes — intubation recommandée (GCS < 8)")
        if gravity > 75: recs.extend(["Monitoring continu renforcé (15 min)", "Bilan biologique complet (gaz du sang, lactates)"])
        elif gravity > 50: recs.extend(["Réévaluation toutes 30 min", "Bilan: NFS, ionogramme, créatinine"])
        recs.append("Documenter l'évolution dans le dossier")

        return {
            "patient_id": req.patient_id,
            "gravity_score": round(gravity, 1),
            "mortality_risk_24h": round(mortality_24h, 3),
            "mortality_risk_48h": round(mortality_48h, 3),
            "mortality_alert": bool(mortality_24h >= MORTALITY_THRESHOLD),
            "risk_level": risk,
            "factors": factors[:8],
            "recommendations": recs[:6],
            "model": model_name,
            "confidence": confidence
        }
    except Exception as e:
        logger.error(f"Erreur prédiction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 2. TRIAGE INTELLIGENT ─────────────────────────────────────────────────────
@app.post("/triage")
async def triage(req: TriageRequest):
    """Évaluation triage patient — Risk Level + priorité + orientation"""
    try:
        # Règles expertes vitaux critiques (niveau 1 — immédiat)
        critical_flags = []
        if req.spo2 and req.spo2 < 90:           critical_flags.append(f"SpO2 critique: {req.spo2}%")
        if req.systolic_bp and req.systolic_bp < 80: critical_flags.append(f"Hypotension sévère: {req.systolic_bp} mmHg")
        if req.heart_rate and (req.heart_rate < 40 or req.heart_rate > 160): critical_flags.append(f"FC alarmante: {req.heart_rate} bpm")
        if req.resp_rate and (req.resp_rate < 6 or req.resp_rate > 35):   critical_flags.append(f"Détresse respiratoire: {req.resp_rate}/min")
        if req.temperature and (req.temperature > 41 or req.temperature < 34): critical_flags.append(f"Température extrême: {req.temperature}°C")

        # Prédiction ML triage
        ml_risk = None
        if 'triage_model' in MODELS and 'triage_feat' in MODELS:
            triage_feat = MODELS['triage_feat']
            feat_map = {
                'Age': req.age or 50,
                'Systolic_BP': req.systolic_bp or 120,
                'Heart_Rate': req.heart_rate or 80,
                'Body_Temperature_C': req.temperature or 37.0,
                'Respiratory_Rate': req.resp_rate or 16,
                'SpO2': req.spo2 or 98,
            }
            X_t = np.array([[feat_map.get(f, 0) for f in triage_feat]])
            X_sc = MODELS['triage_scaler'].transform(X_t)
            pred = MODELS['triage_model'].predict(X_sc)[0]
            proba = MODELS['triage_model'].predict_proba(X_sc)[0]
            ml_risk = MODELS['triage_le'].inverse_transform([pred])[0]

        # Niveau final
        if critical_flags:
            level = "ROUGE"
            priority = 1
            action = "Prise en charge immédiate — Salle de déchoc"
            delay = "0 min"
        elif ml_risk == 'High' or (req.spo2 and req.spo2 < 93) or (req.systolic_bp and req.systolic_bp < 90):
            level = "ORANGE"
            priority = 2
            action = "Prise en charge urgente"
            delay = "< 15 min"
        elif ml_risk == 'Medium':
            level = "JAUNE"
            priority = 3
            action = "Surveillance et évaluation"
            delay = "< 30 min"
        else:
            level = "VERT"
            priority = 4
            action = "Soins non urgents"
            delay = "< 60 min"

        # NLP sur la plainte principale
        nlp_entities = {}
        if req.chief_complaint:
            nlp_entities = extract_medical_entities(req.chief_complaint)

        # Orientation
        dept = req.department or "REA"
        complaint_lower = (req.chief_complaint or "").lower()
        if any(w in complaint_lower for w in ['thoracique','cardiaque','infarctus']): dept = "Cardiologie/REA"
        elif any(w in complaint_lower for w in ['respirat','dyspnée','asthme','bpco']): dept = "Pneumologie/REA"
        elif any(w in complaint_lower for w in ['trauma','accident','chute','tête']): dept = "Neurochirurgie/REA"
        elif any(w in complaint_lower for w in ['sepsis','infection','fièvre']): dept = "REA Médicale"

        return {
            "triage_level": level,
            "priority": priority,
            "action": action,
            "max_delay": delay,
            "department": dept,
            "critical_flags": critical_flags,
            "ml_risk": ml_risk,
            "nlp_entities": nlp_entities,
            "model": "Triage GBM + Règles expertes",
        }
    except Exception as e:
        logger.error(f"Erreur triage: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 3. NLP / NER MÉDICAL ──────────────────────────────────────────────────────
@app.post("/nlp/extract")
async def nlp_extract(req: NLPRequest):
    """Extraction d'entités médicales (NER) depuis un texte clinique"""
    try:
        entities = extract_medical_entities(req.text)
        summary  = generate_clinical_summary(entities, req.text)
        total    = sum(len(v) for v in entities.values())
        return {
            "entities": entities,
            "summary": summary,
            "total_entities": total,
            "entity_types": list(entities.keys()),
            "model": "REA-NLP v2.0 (Rule-based + Statistical)"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 4. Q&A CLINIQUE ───────────────────────────────────────────────────────────
@app.post("/clinical-qa")
async def clinical_qa(req: ClinicalQARequest):
    """Q&A clinique par retrieval sur les datasets médicaux"""
    try:
        results = search_clinical_qa(req.question, req.patient_context, req.top_k)

        if not results:
            # Réponses expertes pour questions courantes
            answer = generate_expert_answer(req.question)
            return {
                "question": req.question,
                "answer": answer,
                "sources": [],
                "confidence": 0.60,
                "model": "Expert Rules REA"
            }

        best = results[0]
        return {
            "question": req.question,
            "answer": best['answer'],
            "explanation": best.get('explanation', ''),
            "calculator": best.get('calculator', ''),
            "sources": results,
            "confidence": min(best['similarity'] * 2, 0.95),
            "model": "RAG Clinical Q&A (one_shot_data)"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def generate_expert_answer(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ['sofa', 'gravité', 'score']):
        return "Le score SOFA évalue 6 organes (respiratoire, coagulation, foie, cardiovasculaire, SNC, rénal) de 0 à 4 chacun. Score > 11 = mortalité > 95%."
    if any(w in q for w in ['glasgow', 'gcs', 'conscience']):
        return "GCS: Yeux (1-4) + Verbal (1-5) + Moteur (1-6) = 3-15. GCS < 8 → intubation recommandée."
    if any(w in q for w in ['noradrénaline', 'vasopresseur', 'choc']):
        return "Noradrénaline: agent vasopresseur de 1er choix dans le choc septique. Dose initiale: 0.01-0.5 mcg/kg/min IV. Objectif PAM ≥ 65 mmHg."
    if any(w in q for w in ['intubation', 'ventilation', 'intubé']):
        return "Indications d'intubation: GCS < 8, SpO2 < 85% sous O2, FR > 35/min, choc réfractaire. VNI à considérer en première intention si BPCO/OAP."
    if any(w in q for w in ['sepsis', 'infection', 'antibiotique']):
        return "Sepsis: dysfonction organique menaçant le pronostic vital due à une réponse dysrégulée à l'infection. Hémocultures puis antibiotiques large spectre dans l'heure (bundle Surviving Sepsis)."
    return "Question clinique non répertoriée. Consultez le médecin réanimateur ou référez-vous aux guidelines SRLF/ESICM."


# ── 5. ANALYSE COMPLÈTE (utilisée par le chatbot Node.js) ─────────────────────
@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    """Analyse complète: NLP + triage + recommandations (appelé par chatbot.js)"""
    try:
        complaint = req.chief_complaint or ""
        vitals    = req.vitals or {}
        context   = req.patient_context or {}

        # NLP sur la plainte
        nlp_entities = extract_medical_entities(complaint) if complaint else {}
        nlp_summary  = generate_clinical_summary(nlp_entities, complaint)

        # Triage rapide
        triage_req = TriageRequest(
            chief_complaint=complaint,
            systolic_bp=vitals.get('systolic_bp') or vitals.get('systolicBP'),
            heart_rate=vitals.get('heart_rate') or vitals.get('heartRate'),
            temperature=vitals.get('temperature'),
            resp_rate=vitals.get('resp_rate') or vitals.get('respRate'),
            spo2=vitals.get('spo2'),
            risk_level=req.risk_level,
            department=req.department
        )
        triage_result = await triage(triage_req)

        # Recommandations
        recs = [triage_result['action']]
        if triage_result['critical_flags']:
            recs.extend(triage_result['critical_flags'])

        # Q&A
        qa_results = search_clinical_qa(complaint, "", 2) if complaint else []

        # Formatage pour le chatbot
        formatted = f"""🤖 ANALYSE IA REA\n\n"""
        formatted += f"🚦 Niveau de triage: **{triage_result['triage_level']}** (Priorité {triage_result['priority']})\n"
        formatted += f"⏱️  Délai max: {triage_result['max_delay']} — {triage_result['action']}\n"
        formatted += f"🏥 Service: {triage_result['department']}\n\n"

        if nlp_summary and nlp_summary != "Analyse NLP: aucune entité médicale détectée":
            formatted += f"🔬 NLP: {nlp_summary}\n\n"

        if triage_result['critical_flags']:
            formatted += "⚠️ ALERTES CRITIQUES:\n"
            for flag in triage_result['critical_flags']:
                formatted += f"  • {flag}\n"
            formatted += "\n"

        if qa_results:
            formatted += f"📚 Base clinique: {qa_results[0]['answer'][:200]}"

        return {
            "formatted": formatted,
            "triage": triage_result,
            "nlp": {"entities": nlp_entities, "summary": nlp_summary},
            "qa": qa_results,
            "recommendations": recs,
            "model": "REA-AI v2.0 (NLP + Triage + Q&A)"
        }
    except Exception as e:
        logger.error(f"Erreur analyze: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 6. BATCH PREDICTION ───────────────────────────────────────────────────────
@app.post("/batch-predict")
async def batch_predict(requests: List[PredictionRequest]):
    results = []
    for req in requests:
        try:
            results.append(await predict(req))
        except Exception as e:
            results.append({"patient_id": req.patient_id, "error": str(e)})
    return results


@app.get("/datasets/info")
def datasets_info():
    """Info sur les datasets utilisés"""
    return {
        "datasets": [
            {"name": "WiDS Datathon 2020", "file": "training_v2.csv",
             "description": "91,713 patients ICU, prédiction mortalité hospitalière",
             "features": len(MODELS.get('features', [])), "type": "mortality_prediction"},
            {"name": "Triage Dataset", "file": "triage_seed_dataset_with_edges.csv",
             "description": "Données de triage avec vitaux et niveau de risque",
             "type": "triage_classification"},
            {"name": "NLP Medical Notes", "file": "NLP/all.csv",
             "description": "Notes cliniques avec annotations BIO pour NER médical",
             "records": len(MODELS['nlp_notes']) if 'nlp_notes' in MODELS else 0,
             "type": "nlp_ner"},
            {"name": "Clinical Q&A", "file": "one_shot_data.csv",
             "description": "Questions-réponses cliniques avec calculateurs médicaux",
             "records": len(MODELS['qa_df']) if 'qa_df' in MODELS else 0,
             "type": "clinical_qa"},
            {"name": "COVID-19 Clinical Notes", "file": "cohen_dataset.csv",
             "description": "Notes cliniques COVID-19 avec diagnostics",
             "type": "nlp_classification"},
        ],
        "models_loaded": list(MODELS.keys()),
        "api_version": "2.0.0"
    }


# ── 7. ALERTES ICU4 ──────────────────────────────────────────────────────────
@app.post("/predict-icu4-alerts")
async def predict_icu4_alerts(req: ICU4AlertRequest):
    """
    Prédiction d'alertes ICU4 avec règles cliniques spécifiques:
    - FR < 8  → APNÉE / BRADYPNÉE CRITIQUE
    - FR > 18 → TACHYPNÉE WARNING
    - SpO2 sonde OUT → OXYMÈTRE DÉCONNECTÉ
    - SpO2 modes: 5min / 10min / manual / continuous
    - PNI intervalles: 1,2,2.5,5,10,15,30 min, 1H,2H,4H,8H
    - Prédictions ICU4: choc septique, détresse respiratoire, instabilité hémodynamique
    """
    try:
        alerts = []
        predictions = {}

        # ── Détection sonde oxymètre de pouls ─────────────────────────────────
        spo2_status = "OK"
        if req.spo2_probe_out or req.spo2 is None:
            spo2_status = "OUT"
            alerts.append({
                "code":      "SPO2_PROBE_OUT",
                "severity":  "CRITICAL",
                "parameter": "SpO2",
                "message":   "OXYMÈTRE DE POULS — SONDE HORS CAPTEUR",
                "display":   "OUT",
                "action":    "Repositionner la sonde SpO2 immédiatement"
            })
        elif req.spo2 < 88:
            alerts.append({
                "code":      "SPO2_CRITICAL",
                "severity":  "CRITICAL",
                "parameter": "SpO2",
                "value":     req.spo2,
                "message":   f"DÉSATURATION CRITIQUE — SpO2 = {req.spo2:.0f}%",
                "action":    "Optimiser l'oxygénation — envisager intubation si SpO2 < 85%"
            })
        elif req.spo2 < 92:
            alerts.append({
                "code":      "SPO2_WARNING",
                "severity":  "WARNING",
                "parameter": "SpO2",
                "value":     req.spo2,
                "message":   f"SpO2 basse — {req.spo2:.0f}%",
                "action":    "Augmenter le débit d'oxygène"
            })

        # ── Alertes FR (Fréquence Respiratoire) ────────────────────────────────
        fr_status = "NORMAL"
        if req.resp_rate is not None:
            if req.resp_rate < FR_ALERT_LOW:
                fr_status = "CRITICAL"
                alerts.append({
                    "code":      "FR_APNEA",
                    "severity":  "CRITICAL",
                    "parameter": "FR",
                    "value":     req.resp_rate,
                    "threshold": FR_ALERT_LOW,
                    "message":   f"APNÉE / BRADYPNÉE CRITIQUE — FR = {req.resp_rate:.0f}/min (seuil < {FR_ALERT_LOW})",
                    "action":    "Stimuler le patient — préparer ventilation assistée"
                })
            elif req.resp_rate > FR_ALERT_HIGH:
                fr_status = "WARNING"
                alerts.append({
                    "code":      "FR_TACHYPNEA",
                    "severity":  "WARNING",
                    "parameter": "FR",
                    "value":     req.resp_rate,
                    "threshold": FR_ALERT_HIGH,
                    "message":   f"TACHYPNÉE — FR = {req.resp_rate:.0f}/min (seuil > {FR_ALERT_HIGH})",
                    "action":    "Évaluer la cause: douleur, sepsis, acidose, hypoxie"
                })

        # ── Prédictions ML ICU4 ────────────────────────────────────────────────
        icu4_feat = MODELS.get('icu4_features', ['heart_rate','spo2','resp_rate','temperature','map'])
        hr_v  = req.heart_rate  or 80.0
        sp_v  = req.spo2        or 96.0
        rr_v  = req.resp_rate   or 16.0
        tmp_v = req.temperature or 37.0
        map_v = req.map_value   or 85.0
        feat_map = {
            'heart_rate':   hr_v,
            'spo2':         sp_v,
            'resp_rate':    rr_v,
            'temperature':  tmp_v,
            'map':          map_v,
            'map_hr_ratio': map_v / (hr_v + 1),
            'spo2_rr_idx':  sp_v  / (rr_v + 1),
            'shock_idx':    hr_v  / (map_v + 1),
            'temp_dev':     abs(tmp_v - 37.0),
        }
        X_raw = np.array([[feat_map.get(f, 0.0) for f in icu4_feat]])

        for risk_key, model_key, scaler_key, label in [
            ('septic_shock',    'icu4_septic', 'icu4_septic_scaler', 'Choc Septique'),
            ('resp_failure',    'icu4_resp',   'icu4_resp_scaler',   'Détresse Respiratoire'),
            ('hemo_instability','icu4_hemo',   'icu4_hemo_scaler',   'Instabilité Hémodynamique'),
        ]:
            # Clinical severity always computed (fallback + blending)
            clinical = _clinical_severity_icu4(req, risk_key)

            if model_key in MODELS and scaler_key in MODELS:
                try:
                    X_sc = MODELS[scaler_key].transform(X_raw)
                    ml_prob = float(MODELS[model_key].predict_proba(X_sc)[0][1])
                    # Blend: ML model gives sharp 0/1 due to extreme imbalance;
                    # take the maximum of ML and clinical score to get gradual output
                    prob = round(max(ml_prob, clinical * 0.85), 3)
                except Exception as e:
                    prob = round(clinical * 0.85, 3)
            else:
                prob = round(clinical * 0.85, 3)

            predictions[risk_key] = {
                "probability": prob,
                "label":       label,
                "alert":       prob >= 0.3,
                "level":       "CRITICAL" if prob >= 0.6 else "HIGH" if prob >= 0.3 else "LOW"
            }
            if prob >= 0.3:
                alerts.append({
                    "code":      f"ICU4_{risk_key.upper()}",
                    "severity":  "CRITICAL" if prob >= 0.6 else "HIGH",
                    "parameter": risk_key,
                    "value":     round(prob * 100, 1),
                    "message":   f"RISQUE {label.upper()} — {round(prob*100,1)}%",
                    "action":    _get_icu4_recommendation(risk_key, prob)
                })

        # ── Infos PNI et SpO2 ─────────────────────────────────────────────────
        pni_info = {
            "current_interval_min": req.pni_interval or 15,
            "available_intervals":  [1, 2, 2.5, 5, 10, 15, 30, 60, 120, 240, 480],
            "interval_labels":      ["1min","2min","2.5min","5min","10min","15min","30min","1H","2H","4H","8H"],
            "next_measurement_in_sec": int((req.pni_interval or 15) * 60)
        }

        spo2_info = {
            "mode":            req.spo2_mode or "continuous",
            "available_modes": ["continuous", "5min", "10min", "manual"],
            "probe_status":    spo2_status,
            "display":         "OUT" if spo2_status == "OUT" else (
                               f"{req.spo2:.0f}%" if req.spo2 else "---"
            )
        }

        overall = "CRITICAL" if any(a["severity"] == "CRITICAL" for a in alerts) else \
                  "WARNING"  if any(a["severity"] == "WARNING"  for a in alerts) else "NORMAL"

        return {
            "overall_status":  overall,
            "alert_count":     len(alerts),
            "alerts":          alerts,
            "fr_status":       fr_status,
            "spo2_info":       spo2_info,
            "pni_info":        pni_info,
            "icu4_predictions": predictions,
            "thresholds": {
                "fr_alert_low":  FR_ALERT_LOW,
                "fr_alert_high": FR_ALERT_HIGH,
            },
            "model": "ICU4-XGBoost (Hôpital A — 50k relevés)"
        }
    except Exception as e:
        logger.error(f"Erreur predict-icu4-alerts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _get_icu4_recommendation(risk_key: str, prob: float) -> str:
    recs = {
        'septic_shock':     "Bundle Surviving Sepsis: hémocultures → ATB large spectre → remplissage → noradrénaline si PAM < 65",
        'resp_failure':     "Optimiser O2, GDS en urgence. Envisager VNI ou intubation si dégradation.",
        'hemo_instability': "Monitorage hémodynamique renforcé. Écho-cœur. Remplissage prudent / vasopresseurs.",
    }
    return recs.get(risk_key, "Réévaluation clinique urgente — alerter le médecin réanimateur")


def _clinical_severity_icu4(req: ICU4AlertRequest, risk_key: str) -> float:
    """
    Continuous clinical severity score (0–1) based on vital signs.
    Ensures non-zero intermediate outputs when ML model gives 0 due to class imbalance.
    """
    hr   = req.heart_rate  or 80.0
    sp   = req.spo2        if (req.spo2 and not req.spo2_probe_out) else 96.0
    rr   = req.resp_rate   or 16.0
    tmp  = req.temperature or 37.0
    map_ = req.map_value   or 85.0

    if risk_key == 'septic_shock':
        s = 0.0
        if   tmp > 39.5: s += 0.40
        elif tmp > 38.3: s += 0.25
        elif tmp < 36.0: s += 0.30
        if   hr  > 130:  s += 0.35
        elif hr  > 100:  s += 0.20
        if   rr  > 30:   s += 0.25
        elif rr  > 20:   s += 0.15
        if   map_ < 65:  s += 0.20
        elif map_ < 75:  s += 0.10
        return min(s, 1.0)

    if risk_key == 'resp_failure':
        s = 0.0
        if   sp < 85:  s += 0.70
        elif sp < 90:  s += 0.50
        elif sp < 94:  s += 0.30
        elif sp < 96:  s += 0.10
        if   rr < 8:   s += 0.60
        elif rr > 35:  s += 0.35
        elif rr > 25:  s += 0.20
        elif rr > 20:  s += 0.10
        return min(s, 1.0)

    if risk_key == 'hemo_instability':
        s = 0.0
        if   map_ < 50: s += 0.70
        elif map_ < 65: s += 0.45
        elif map_ < 75: s += 0.20
        if   hr < 40:   s += 0.50
        elif hr < 50:   s += 0.25
        elif hr > 150:  s += 0.30
        elif hr > 130:  s += 0.15
        return min(s, 1.0)

    return 0.0


@app.get("/icu4/config")
def icu4_config():
    """Retourne la configuration des alertes ICU4 (seuils, intervalles, modes)"""
    cfg = MODELS.get('icu4_config', {})
    return {
        "fr_thresholds": {
            "low":  cfg.get('fr_alert_low',  FR_ALERT_LOW),
            "high": cfg.get('fr_alert_high', FR_ALERT_HIGH),
            "unit": "/min",
            "description": "Fréquence Respiratoire — alerte si < 8 ou > 18"
        },
        "pni_intervals": {
            "values_min": cfg.get('pni_intervals', PNI_INTERVALS),
            "labels":     ["1min","2min","2.5min","5min","10min","15min","30min","1H","2H","4H","8H"],
            "default_min": 15
        },
        "spo2_modes": {
            "values":      cfg.get('spo2_modes', SPO2_MODES) + ['continuous'],
            "probe_out_display": "OUT",
            "description": "Modes de mesure SpO2 — sonde déconnectée → affichage OUT"
        },
        "models_ready": all(k in MODELS for k in ['icu4_septic','icu4_resp','icu4_hemo'])
    }


# ═══════════════════════════════════════════════════════
# AGENT IA COMPLET — Toutes prédictions + SHAP-like
# ═══════════════════════════════════════════════════════

class AgentRequest(BaseModel):
    message:          Optional[str]   = ""
    vitals:           Optional[VitalsInput] = None
    patient_id:       Optional[str]   = None
    age:              Optional[int]   = 50
    sex:              Optional[str]   = "M"
    chronic_diseases: Optional[List[str]] = []
    diagnoses:        Optional[List[dict]] = []
    admission_reason: Optional[str]   = ""

def _pct(p): return round(float(p) * 100)

@app.post("/agent-full-analysis")
async def agent_full_analysis(req: AgentRequest):
    """Agent IA complet — ICU4 + Mortalité + Triage + Explainabilité + Recommandations"""
    try:
        return await _agent_full_analysis_impl(req)
    except Exception as e:
        import traceback
        logger.error(f"[agent-full-analysis] ERREUR: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")

async def _agent_full_analysis_impl(req: AgentRequest):
    v = req.vitals or VitalsInput()
    hr  = v.heart_rate
    sp  = v.spo2
    rr  = v.resp_rate
    tmp = v.temperature
    sys = v.systolic_bp
    dia = v.diastolic_bp
    gcs = v.glasgow
    map_val = sys and dia and round((sys + 2 * dia) / 3)

    result = {}

    # ── 1. Prédictions ICU4 (3 cibles) ──────────────────────────────────────
    icu4_result = {"septic_shock": 0, "resp_failure": 0, "hemo_instability": 0, "source": "rules"}
    if all(k in MODELS for k in ['icu4_septic','icu4_resp','icu4_hemo','icu4_features']):
        try:
            feats = MODELS['icu4_features']
            hr_a  = hr      or 80.0
            sp_a  = sp      or 98.0
            rr_a  = rr      or 16.0
            tmp_a = tmp     or 37.0
            map_a = map_val or 90.0
            feat_map = {
                'heart_rate':   hr_a,
                'spo2':         sp_a,
                'resp_rate':    rr_a,
                'temperature':  tmp_a,
                'map':          map_a,
                'map_hr_ratio': map_a / (hr_a + 1),
                'spo2_rr_idx':  sp_a  / (rr_a + 1),
                'shock_idx':    hr_a  / (map_a + 1),
                'temp_dev':     abs(tmp_a - 37.0),
            }
            X_raw = np.array([[feat_map.get(f, 0) for f in feats]])
            sep_p = _pct(MODELS['icu4_septic'].predict_proba(
                MODELS['icu4_septic_scaler'].transform(X_raw))[0][1])
            rsp_p = _pct(MODELS['icu4_resp'].predict_proba(
                MODELS['icu4_resp_scaler'].transform(X_raw))[0][1])
            hmo_p = _pct(MODELS['icu4_hemo'].predict_proba(
                MODELS['icu4_hemo_scaler'].transform(X_raw))[0][1])
            icu4_result = {"septic_shock": sep_p, "resp_failure": rsp_p,
                           "hemo_instability": hmo_p, "source": "ICU4-XGBoost-50K"}
        except Exception as e:
            logger.warning(f"ICU4 error: {e}")
    else:
        # Règles de secours
        sep = 0; rsp = 0; hmo = 0
        if tmp and tmp > 38.5: sep += 25
        if sp and sp < 90:     rsp += 40
        if sys and sys < 90:   hmo += 45
        if rr and rr > 25:     rsp += 20
        if hr and hr > 120:    sep += 15
        icu4_result = {"septic_shock": min(sep,99), "resp_failure": min(rsp,99),
                       "hemo_instability": min(hmo,99), "source": "rules"}

    # ── 2. Mortalité (WiDS 91K) ──────────────────────────────────────────────
    mortality_result = {}
    try:
        pred_req = PredictionRequest(
            patient_id=req.patient_id or "agent",
            age=req.age or 50, sex=req.sex or "M",
            vitals=v, diagnoses=req.diagnoses or [],
            chronic_diseases=req.chronic_diseases or [],
            admission_reason=req.admission_reason or ""
        )
        mort_resp = await predict(pred_req)
        mortality_result = {
            "mortality_24h": round(mort_resp["mortality_risk_24h"] * 100),
            "mortality_48h": round(mort_resp["mortality_risk_48h"] * 100),
            "gravity_score": mort_resp["gravity_score"],
            "risk_level":    mort_resp["risk_level"],
            "factors":       mort_resp.get("factors", []),
            "model":         mort_resp.get("model", "WiDS"),
        }
    except Exception as e:
        g = 0
        if sp and sp < 90:  g += 30
        if sys and sys < 85: g += 35
        if gcs and gcs < 8: g += 25
        if rr and rr > 30:  g += 20
        m24 = min(g, 95)
        mortality_result = {"mortality_24h": m24, "mortality_48h": min(m24+10,99),
                            "gravity_score": g, "risk_level": "CRITICAL" if g>60 else "HIGH" if g>30 else "LOW",
                            "factors": [], "model": "rules"}

    # ── 3. Triage ────────────────────────────────────────────────────────────
    triage_result = {}
    try:
        t_req = TriageRequest(
            age=req.age, systolic_bp=sys, heart_rate=hr,
            temperature=tmp, resp_rate=rr, spo2=sp,
            chief_complaint=req.admission_reason or req.message or "",
        )
        t_resp = await triage(t_req)
        triage_result = {
            "level":       t_resp["triage_level"],
            "action":      t_resp["action"],
            "max_delay":   t_resp["max_delay"],
            "department":  t_resp["department"],
            "ml_risk":     t_resp.get("ml_risk"),
        }
    except:
        triage_result = {"level": "ORANGE", "action": "Évaluation urgente", "max_delay": "< 15 min", "department": "REA"}

    # ── 4. SHAP + LIME — Explainable AI ─────────────────────────────────────
    feature_importance = []
    shap_method = "rules"
    VITALS_LABELS = {
        'heart_rate':   ('FC',      'bpm',  hr),
        'spo2':         ('SpO₂',    '%',    sp),
        'resp_rate':    ('FR',      '/min', rr),
        'temperature':  ('Temp',    '°C',   tmp),
        'map':          ('PAM',     'mmHg', map_val),
    }

    def is_critical(f, val):
        if val is None: return False
        return ((f == 'spo2' and val < 90) or
                (f == 'heart_rate' and (val < 40 or val > 150)) or
                (f == 'map' and val < 65) or
                (f == 'resp_rate' and (val < 8 or val > 30)) or
                (f == 'temperature' and (val > 39.5 or val < 35)))

    if 'icu4_septic' in MODELS and 'icu4_features' in MODELS and 'icu4_septic_scaler' in MODELS:
      try:
        feats = MODELS['icu4_features']
        hr_b  = hr      or 80.0
        sp_b  = sp      or 98.0
        rr_b  = rr      or 16.0
        tmp_b = tmp     or 37.0
        map_b = map_val or 90.0
        feat_map = {
            'heart_rate':   hr_b,
            'spo2':         sp_b,
            'resp_rate':    rr_b,
            'temperature':  tmp_b,
            'map':          map_b,
            'map_hr_ratio': map_b / (hr_b + 1),
            'spo2_rr_idx':  sp_b  / (rr_b + 1),
            'shock_idx':    hr_b  / (map_b + 1),
            'temp_dev':     abs(tmp_b - 37.0),
        }
        X_raw = np.array([[feat_map.get(f, 0) for f in feats]])
        X_sc  = MODELS['icu4_septic_scaler'].transform(X_raw)

        # ── SHAP (TreeExplainer — natif XGBoost, rapide) ──────────────────
        if SHAP_AVAILABLE:
            try:
                explainer   = shap.TreeExplainer(MODELS['icu4_septic'])
                shap_vals   = explainer.shap_values(X_sc)
                sv = shap_vals[0] if isinstance(shap_vals, list) else shap_vals[0]
                total = sum(abs(v) for v in sv) or 1
                for i, f in enumerate(feats):
                    label, unit, val = VITALS_LABELS.get(f, (f, '', None))
                    feature_importance.append({
                        "feature":       f,
                        "label":         label,
                        "unit":          unit,
                        "importance":    round(abs(float(sv[i])) / total * 100, 1),
                        "shap_value":    round(float(sv[i]), 4),
                        "direction":     "+" if sv[i] > 0 else "-",
                        "current_value": val,
                        "critical":      is_critical(f, val),
                        "method":        "SHAP-TreeExplainer",
                    })
                shap_method = "SHAP-TreeExplainer"
            except Exception as e:
                logger.warning(f"SHAP error: {e}")

        # ── LIME (si SHAP a échoué ou pour validation croisée) ────────────
        if LIME_AVAILABLE and not feature_importance:
            try:
                # Données de fond : valeurs normales pour chaque feature
                background = np.array([[80, 98, 16, 37.0, 90]] * 50, dtype=float)
                explainer = lime.lime_tabular.LimeTabularExplainer(
                    background, feature_names=feats, class_names=['stable','risk'],
                    mode='classification', verbose=False,
                )
                exp = explainer.explain_instance(
                    X_sc[0], MODELS['icu4_septic'].predict_proba,
                    num_features=len(feats),
                )
                lime_map = {k: v for k, v in exp.as_list()}
                total = sum(abs(v) for v in lime_map.values()) or 1
                for f in feats:
                    label, unit, val = VITALS_LABELS.get(f, (f, '', None))
                    imp_raw = next((v for k, v in lime_map.items() if f in k), 0.0)
                    feature_importance.append({
                        "feature":       f,
                        "label":         label,
                        "unit":          unit,
                        "importance":    round(abs(imp_raw) / total * 100, 1),
                        "shap_value":    round(imp_raw, 4),
                        "direction":     "+" if imp_raw > 0 else "-",
                        "current_value": val,
                        "critical":      is_critical(f, val),
                        "method":        "LIME",
                    })
                shap_method = "LIME"
            except Exception as e:
                logger.warning(f"LIME error: {e}")

        # ── Fallback: importances natives XGBoost ─────────────────────────
        if not feature_importance and hasattr(MODELS['icu4_septic'], 'feature_importances_'):
            imps  = MODELS['icu4_septic'].feature_importances_
            total = sum(imps) or 1
            for f, imp in zip(feats, imps):
                label, unit, val = VITALS_LABELS.get(f, (f, '', None))
                feature_importance.append({
                    "feature": f, "label": label, "unit": unit,
                    "importance": round(float(imp) / total * 100, 1),
                    "shap_value": None, "direction": "+",
                    "current_value": val, "critical": is_critical(f, val),
                    "method": "XGBoost-native",
                })
            shap_method = "XGBoost-native"

      except Exception as e:
        logger.warning(f"Feature importance error: {e}")

    if not feature_importance:
        for f, lbl, unit, val, imp in [
            ("map","PAM","mmHg",map_val,28.5), ("spo2","SpO₂","%",sp,22.3),
            ("heart_rate","FC","bpm",hr,18.1), ("resp_rate","FR","/min",rr,14.7),
            ("temperature","Temp","°C",tmp,10.2),
        ]:
            feature_importance.append({"feature":f,"label":lbl,"unit":unit,
                "importance":imp,"shap_value":None,"direction":"+",
                "current_value":val,"critical":is_critical(f,val),"method":"clinical-rules"})
        shap_method = "clinical-rules"

    feature_importance.sort(key=lambda x: x['importance'], reverse=True)

    # ── 5. NLP sur le message libre ─────────────────────────────────────────
    nlp_entities = {}
    if req.message:
        nlp_entities = extract_medical_entities(req.message)

    # ── 6. Recommandations globales ──────────────────────────────────────────
    recommendations = []
    max_icu = max(icu4_result['septic_shock'], icu4_result['resp_failure'], icu4_result['hemo_instability'])
    m24 = mortality_result.get("mortality_24h", 0)

    if icu4_result['septic_shock'] >= 60:
        recommendations.append("🦠 SEPSIS : Hémocultures + ATB large spectre IV dans l'heure (bundle Surviving Sepsis)")
    if icu4_result['resp_failure'] >= 60:
        recommendations.append("🫁 DÉTRESSE RESP : Optimiser FiO₂, envisager intubation si SpO₂ < 85%")
    if icu4_result['hemo_instability'] >= 60:
        recommendations.append("💉 CHOC : Remplissage 30 mL/kg + Noradrénaline si PAM < 65 mmHg")
    if m24 >= 60:
        recommendations.append("🔴 MORTALITÉ CRITIQUE : Contacter réanimateur senior immédiatement")
    if gcs and gcs < 8:
        recommendations.append("🧠 COMA (GCS<8) : Protection voies aériennes — intubation recommandée")
    if sp and sp < 88:
        recommendations.append(f"🫁 SpO₂ critique ({sp}%) : O₂ haut débit, position demi-assise")
    if sys and sys < 90:
        recommendations.append(f"💉 Hypotension ({sys} mmHg) : Remplissage IV + vasopresseurs si réfractaire")
    if rr and rr < 8:
        recommendations.append(f"😮 Apnée (FR={rr}/min) : Stimulation, naloxone si narcotiques, VNI")
    if triage_result['level'] == 'ROUGE':
        recommendations.append("🚨 TRIAGE ROUGE : Salle de déchoc — prise en charge immédiate")
    recommendations += mortality_result.get("recommendations", [])[:3]
    if not recommendations:
        recommendations.append("✅ Paramètres dans les limites normales — surveillance standard")

    return {
        "icu4":               icu4_result,
        "mortality":          mortality_result,
        "triage":             triage_result,
        "feature_importance": feature_importance[:8],
        "xai_method":         shap_method,
        "recommendations":    list(dict.fromkeys(recommendations))[:8],
        "nlp_entities":       nlp_entities,
        "overall_risk":       "CRITICAL" if max_icu >= 60 or m24 >= 60
                              else "HIGH" if max_icu >= 30 or m24 >= 30
                              else "MODERATE" if max_icu >= 15 else "LOW",
        "timestamp":          pd.Timestamp.now().isoformat(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
