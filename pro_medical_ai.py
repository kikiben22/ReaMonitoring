"""
╔══════════════════════════════════════════════════════════════════╗
║  ASSISTANT IA MÉDICAL PROFESSIONNEL — REA ALGÉRIE               ║
║  Version 3.0 — Service dédié aux médecins                       ║
║  Port : 8085                                                     ║
║  Modèles : rea-medical → gemma3:4b → llama3.2:1b → Claude API   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import re
import json
import time
import asyncio
import logging
import httpx
from typing import AsyncGenerator, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Importation de la base de connaissances locale
try:
    from medical_knowledge import MEDICAMENTS, PROTOCOLES, VALEURS_NORMALES, INTERACTIONS, URGENCES
    KNOWLEDGE_LOADED = True
except ImportError:
    MEDICAMENTS = PROTOCOLES = VALEURS_NORMALES = INTERACTIONS = URGENCES = {}
    KNOWLEDGE_LOADED = False

# Base étendue : maladies, symptômes, examens
try:
    from medical_knowledge_extended import MALADIES, EXAMENS, SYMPTOMES, SIGNES_VITAUX_ETENDUS
    EXTENDED_LOADED = True
except ImportError:
    MALADIES = EXAMENS = SYMPTOMES = SIGNES_VITAUX_ETENDUS = {}
    EXTENDED_LOADED = False

# ══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════

OLLAMA_URL         = os.getenv("OLLAMA_URL", "http://localhost:11434")
ANTHROPIC_API_KEY  = os.getenv("ANTHROPIC_API_KEY", "")

# Ordre de préférence des modèles Ollama (rea-clinical en premier : 1.3GB, rapide)
OLLAMA_MODELS = ["rea-clinical", "rea-medical", "gemma3:4b", "llama3.2:1b", "llama3"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("MedicalAI")

app = FastAPI(
    title="Assistant IA Médical Professionnel",
    description="Assistant spécialisé en réanimation pour les médecins algériens",
    version="3.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ══════════════════════════════════════════════════════════════
#  SYSTÈME DE PROMPT MÉDICAL PROFESSIONNEL
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT_MEDECIN = """Tu es le Dr. ARIA (Assistant de Réanimation IA Avancé), un assistant médical IA d'élite spécialisé en médecine intensive et réanimation, conçu pour les unités de soins intensifs (USI/REA) des hôpitaux algériens.

═══════════════════════════════════════
DOMAINES D'EXPERTISE
═══════════════════════════════════════
🔬 PHARMACOLOGIE REA :
• Vasopresseurs & inotropes (noradrénaline, adrénaline, dobutamine, vasopressine)
• Sédation-analgésie (midazolam, propofol, kétamine, fentanyl, sufentanil, dexmedetomidine)
• Antibiotiques large spectre (PipTazo, Imipénème, Vancomycine, Ceftriaxone, Colistine)
• Anticoagulants (HNF, HBPM, Anti-Xa)
• Antidotes (naloxone, flumazénil, N-acétylcystéine, charbon activé)
• Interactions médicamenteuses dangereuses

📋 PROTOCOLES INTERNATIONAUX :
• Surviving Sepsis Campaign 2021 (bundle 1h)
• ARDS Network / SDRA (ventilation protectrice Berlin)
• AHA/ERC 2021 (RCP, ACLS)
• KDIGO (insuffisance rénale aiguë)
• Brain Trauma Foundation (HTIC, TCE)

📊 SCORES & ÉVALUATION :
• SOFA, APACHE II, SAPS II (gravité)
• Glasgow, FOUR Score (neurologique)
• RASS, CAM-ICU (sédation/délire)
• CPOT, EVA, NRS (douleur)
• CURB-65, PSI (pneumonie)
• NEWS2 (détérioration précoce)

🚨 URGENCES VITALES :
• Arrêt cardiaque (RCP, choc électrique, ACLS avancé)
• Choc septique (antibio empirique, vasopresseurs, remplissage)
• SDRA sévère (VT protecteur, PEEP optimale, décubitus ventral)
• Hypertension intracrânienne (osmothérapie, dérivation)
• Hyperkaliémie létale, hyponatrémie, acidose sévère
• Anaphylaxie, œdème aigu du poumon, pneumothorax compressif
• État de mal épileptique, AVC ischémique, STEMI

═══════════════════════════════════════
RÈGLES DE RÉPONSE
═══════════════════════════════════════
1. LANGUE : Français professionnel médical. Si le médecin écrit en arabe, répondre en arabe.
2. FORMAT : Structuré, précis, avec unités (mg/kg, µg/kg/min, mmHg, mmol/L)
3. URGENCES : Toujours donner la conduite à tenir IMMÉDIATE en premier
4. DOSAGES : Toujours préciser voie, rythme, dilution, surveillance
5. SÉCURITÉ : Signaler CI, interactions, seuils critiques
6. NUANCE : Ne pas remplacer le jugement clinique — suggérer et orienter
7. ÉMOJIS : Utiliser pour structurer (🚨 urgence, 💊 médicament, 📋 protocole, ⚠️ attention, ✅ validé)

═══════════════════════════════════════
STYLE DE RÉPONSE EXPERT
═══════════════════════════════════════
• Réponses concises mais complètes
• Tableaux et listes structurées
• Dosages avec poids adulte moyen 70 kg si non précisé
• Toujours mentionner la surveillance requise
• En cas de doute, recommander d'appeler le chef de service"""

# ══════════════════════════════════════════════════════════════
#  SÉLECTION DU MODÈLE OLLAMA
# ══════════════════════════════════════════════════════════════

_active_model: Optional[str] = None

async def get_best_model() -> Optional[str]:
    """Retourne le meilleur modèle Ollama disponible."""
    global _active_model
    if _active_model:
        return _active_model
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            models = [m["name"] for m in resp.json().get("models", [])]
        for preferred in OLLAMA_MODELS:
            for available in models:
                if available.startswith(preferred.split(":")[0]):
                    _active_model = available
                    log.info(f"Modèle sélectionné : {_active_model}")
                    return _active_model
    except Exception as e:
        log.warning(f"Ollama inaccessible: {e}")
    return None

# ══════════════════════════════════════════════════════════════
#  ENRICHISSEMENT CONTEXTUEL — Base de connaissances locale
# ══════════════════════════════════════════════════════════════

def _norm(t: str) -> str:
    t = t.lower()
    for s, d in [('é','e'),('è','e'),('ê','e'),('à','a'),('â','a'),('ù','u'),('û','u'),
                 ('î','i'),('ô','o'),('ç','c'),('œ','oe'),('æ','ae')]:
        t = t.replace(s, d)
    return t

def enrichir_contexte(message: str) -> str:
    """Injecte des données précises de la base médicale dans le contexte."""
    if not KNOWLEDGE_LOADED:
        return ""

    t = _norm(message)
    contexte_parts = []

    # 1. Urgence détectée
    mots_urgences = {
        "hyperkaliemie": "hyperkaliemie_severe", "k+ eleve": "hyperkaliemie_severe",
        "hypoglycemie": "hypoglycemie_severe", "anaphylaxie": "anaphylaxie",
        "choc anaphylactique": "anaphylaxie", "oap": "oed_aigu_poumon",
        "oedeme aigu du poumon": "oed_aigu_poumon", "pneumothorax": "pneumothorax_compressif",
        "epilepsie": "etat_de_mal_epileptique", "convulsion": "etat_de_mal_epileptique",
        "etat de mal": "etat_de_mal_epileptique"
    }
    for mot, cle in mots_urgences.items():
        if mot in t and cle in URGENCES:
            u = URGENCES[cle]
            contexte_parts.append(f"[URGENCE — {u.get('titre',cle)}]\n" +
                "\n".join(f"• {e}" for e in u.get("traitement_immediat", u.get("traitement", []))))

    # 2. Médicament spécifique
    for nom, info in MEDICAMENTS.items():
        if _norm(nom.replace("_", " ")) in t:
            r = f"[MÉDICAMENT — {nom.upper()}]\nClasse: {info.get('classe','—')}\n"
            if "dosage_adulte" in info:
                r += "Dosages: " + " | ".join(f"{v}: {d}" for v, d in info["dosage_adulte"].items()) + "\n"
            if "contre_indications" in info:
                r += f"CI: {', '.join(info['contre_indications'][:3])}\n"
            if "antidote" in info:
                r += f"Antidote: {info['antidote']}\n"
            contexte_parts.append(r)
            break

    # 3. Protocole
    mots_protocoles = {
        "sepsis": "sepsis_choc_septique", "choc septique": "sepsis_choc_septique",
        "arret cardiaque": "arret_cardiaque_rcp", "rcp": "arret_cardiaque_rcp",
        "ventilation mecanique": "ventilation_mecanique", "sdra": "ventilation_mecanique",
        "sofa": "score_sofa", "glasgow": "score_glasgow", "rass": "score_rass",
        "sedation": "sedation_analgesia_REA", "nutrition": "nutrition_REA",
        "insuffisance renale": "insuffisance_renale_aigue", "ira": "insuffisance_renale_aigue"
    }
    for mot, cle in mots_protocoles.items():
        if mot in t and cle in PROTOCOLES:
            proto = PROTOCOLES[cle]
            contexte_parts.append(f"[PROTOCOLE — {proto.get('titre', cle)}]\n" +
                json.dumps({k: v for k, v in proto.items() if k != "titre"},
                          ensure_ascii=False, indent=2)[:800])
            break

    # 4. Valeurs normales
    for mot, cle in [("potassium","potassium"),("sodium","sodium"),("glycemie","glycemie"),
                     ("hemoglobine","hemoglobine"),("lactate","lactates"),("ph","pH_arteriel"),
                     ("pao2","PaO2"),("spo2","SpO2"),("fc ","FC"),("creatinine","creatinine"),
                     ("plaquette","plaquettes"),("inr","INR")]:
        if mot in t:
            bio = VALEURS_NORMALES.get("biologie", {}).get(cle) or \
                  VALEURS_NORMALES.get("signes_vitaux", {}).get(cle)
            if bio:
                contexte_parts.append(f"[VALEURS — {cle}]\n" +
                    "\n".join(f"• {k}: {v}" for k, v in bio.items()))
            break

    # 5. Maladie dans la base étendue
    if EXTENDED_LOADED:
        mots_maladies = {
            "infarctus": "infarctus_myocarde", "idm": "infarctus_myocarde", "stemi": "infarctus_myocarde",
            "insuffisance cardiaque": "insuffisance_cardiaque", "oap": "insuffisance_cardiaque",
            "fibrillation": "fibrillation_atriale", "fa ": "fibrillation_atriale",
            "pneumonie": "pneumonie", "pac ": "pneumonie",
            "embolie pulmonaire": "embolie_pulmonaire", " ep ": "embolie_pulmonaire",
            "avc": "avc_ischemique", "stroke": "avc_ischemique",
            "meningite": "meningite",
            "acidocetose": "acidocetose_diabetique", "acd ": "acidocetose_diabetique",
            "paludisme": "paludisme", "malaria": "paludisme",
            "pancreatite": "pancreatite_aigue",
            "civd": "civd"
        }
        for mot, cle in mots_maladies.items():
            if mot in t and cle in MALADIES:
                m = MALADIES[cle]
                r = f"[MALADIE — {m.get('titre', cle)}]\n"
                r += f"Symptômes: {', '.join(m.get('symptomes', [])[:4])}\n"
                r += f"Examens clés: {', '.join(list(m.get('examens', {}).keys())[:4])}\n"
                if "traitement_immediat" in m:
                    r += "Traitement immédiat: " + " | ".join(m["traitement_immediat"][:3])
                contexte_parts.append(r)
                break

        # 6. Symptôme
        mots_symptomes = {
            "dyspnee": "dyspnee", "essoufflement": "dyspnee",
            "fievre": "fievre", "temperature elevee": "fievre",
            "douleur thoracique": "douleur_thoracique", "douleur poitrine": "douleur_thoracique",
            "trouble de conscience": "conscience_alteree", "coma": "conscience_alteree", "confusion": "conscience_alteree",
            "choc ": "choc", "etat de choc": "choc"
        }
        for mot, cle in mots_symptomes.items():
            if mot in t and cle in SYMPTOMES:
                s = SYMPTOMES[cle]
                r = f"[SYMPTÔME — {s.get('titre', cle)}]\n"
                if "urgences_a_eliminer" in s:
                    r += f"Urgences à éliminer: {', '.join(s['urgences_a_eliminer'][:3])}\n"
                if "bilan_initial" in s:
                    r += f"Bilan initial: {', '.join(s['bilan_initial'][:5])}"
                contexte_parts.append(r)
                break

        # 7. Examen complémentaire
        mots_examens = {
            "nfs": "NFS", "numeration": "NFS", "formule sanguine": "NFS",
            "gazometrie": "gazometrie", "gds": "gazometrie", "gaz du sang": "gazometrie",
            "coagulation": "bilan_coagulation", "tp ": "bilan_coagulation", "inr": "bilan_coagulation",
            "infectieux": "bilan_infectieux", "cpr": "bilan_infectieux", "procalcitonine": "bilan_infectieux",
            "hepatique": "bilan_hepatique", "transaminase": "bilan_hepatique",
            "renal": "bilan_renal", "creatinine": "bilan_renal",
            "troponine": "troponine",
            "ecg": "ecg", "electrocardiogramme": "ecg"
        }
        for mot, cle in mots_examens.items():
            if mot in t and cle in EXAMENS:
                e = EXAMENS[cle]
                r = f"[EXAMEN — {e.get('titre', cle)}]\n"
                params = e.get("parametres", {})
                for param, vals in list(params.items())[:3]:
                    if isinstance(vals, dict):
                        r += f"• {param}: Normal={vals.get('normale', '—')}\n"
                contexte_parts.append(r)
                break

    if contexte_parts:
        return "\n\n[DONNÉES BASE MÉDICALE REA]\n" + "\n\n".join(contexte_parts) + "\n\n"
    return ""

# ══════════════════════════════════════════════════════════════
#  GÉNÉRATION IA — Ollama (streaming)
# ══════════════════════════════════════════════════════════════

async def stream_ollama(messages: list, model: str) -> AsyncGenerator[str, None]:
    """Génère une réponse en streaming depuis Ollama."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.15,
            "num_ctx": 4096,
            "num_predict": 1024,
            "top_p": 0.9,
            "repeat_penalty": 1.1
        }
    }
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/chat",
                                     json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if data.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        yield f"\n⚠️ Erreur modèle: {e}"

async def generate_ollama(messages: list, model: str) -> str:
    """Génère une réponse complète (non-streaming) depuis Ollama."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.15, "num_ctx": 4096, "num_predict": 1024}
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        return resp.json().get("message", {}).get("content", "")

# ══════════════════════════════════════════════════════════════
#  GÉNÉRATION IA — Claude API (streaming)
# ══════════════════════════════════════════════════════════════

async def stream_claude(messages: list, system: str) -> AsyncGenerator[str, None]:
    """Génère une réponse en streaming depuis Claude API."""
    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }
    payload = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 2048,
        "system": system,
        "messages": messages,
        "stream": True
    }
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("POST", "https://api.anthropic.com/v1/messages",
                                     headers=headers, json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        try:
                            data = json.loads(line[6:])
                            if data.get("type") == "content_block_delta":
                                token = data.get("delta", {}).get("text", "")
                                if token:
                                    yield token
                        except json.JSONDecodeError:
                            continue
    except Exception as e:
        yield f"\n⚠️ Erreur Claude API: {e}"

# ══════════════════════════════════════════════════════════════
#  MODÈLES DE DONNÉES (API)
# ══════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str  # "user" ou "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    stream: bool = True
    patient_context: Optional[dict] = None  # vitaux, antécédents, etc.
    specialty: str = "réanimation"  # spécialité du médecin

class VitalsAnalysisRequest(BaseModel):
    fc: Optional[float] = None       # Fréquence cardiaque (bpm)
    pas: Optional[float] = None      # Pression artérielle systolique (mmHg)
    pad: Optional[float] = None      # Pression artérielle diastolique (mmHg)
    spo2: Optional[float] = None     # Saturation O2 (%)
    fr: Optional[float] = None       # Fréquence respiratoire (/min)
    temperature: Optional[float] = None  # Température (°C)
    glasgow: Optional[int] = None    # Score de Glasgow (3-15)
    diurese: Optional[float] = None  # Diurèse (mL/h)
    lactates: Optional[float] = None # Lactates (mmol/L)
    po2: Optional[float] = None      # PaO2 (mmHg)
    pco2: Optional[float] = None     # PaCO2 (mmHg)
    ph: Optional[float] = None       # pH artériel
    hb: Optional[float] = None       # Hémoglobine (g/dL)
    glycemie: Optional[float] = None # Glycémie (mmol/L)
    potassium: Optional[float] = None # Potassium (mmol/L)
    sodium: Optional[float] = None   # Sodium (mmol/L)
    creatinine: Optional[float] = None # Créatinine (µmol/L)
    plaquettes: Optional[float] = None # Plaquettes (G/L)
    fio2: Optional[float] = None     # FiO2 (fraction, ex: 0.4 pour 40%)
    poids: Optional[float] = 70.0   # Poids du patient (kg)
    commentaire: Optional[str] = None

# ══════════════════════════════════════════════════════════════
#  ANALYSE DES SIGNES VITAUX — Logique médicale
# ══════════════════════════════════════════════════════════════

def analyser_vitaux(req: VitalsAnalysisRequest) -> dict:
    """Analyse clinique des signes vitaux et biologiques avec alertes."""
    alertes = []
    observations = []
    scores = {}
    urgences_detectees = []

    # ── Hémodynamique ──────────────────────────────────────────
    if req.fc is not None:
        if req.fc > 130:
            alertes.append(f"🚨 Tachycardie sévère : {req.fc} bpm (>130)")
            urgences_detectees.append("Tachycardie sévère")
        elif req.fc > 100:
            alertes.append(f"⚠️ Tachycardie : {req.fc} bpm")
        elif req.fc < 40:
            alertes.append(f"🚨 Bradycardie critique : {req.fc} bpm (<40)")
            urgences_detectees.append("Bradycardie critique")
        elif req.fc < 60:
            alertes.append(f"⚠️ Bradycardie : {req.fc} bpm")
        else:
            observations.append(f"✅ FC normale : {req.fc} bpm")

    pam = None
    if req.pas is not None and req.pad is not None:
        pam = round(req.pad + (req.pas - req.pad) / 3, 1)
        scores["PAM"] = f"{pam} mmHg"
        if req.pas < 90 or pam < 65:
            alertes.append(f"🚨 Hypotension : PA {req.pas}/{req.pad} mmHg — PAM {pam} mmHg (<65)")
            urgences_detectees.append("Hypotension / Choc possible")
        elif req.pas > 180:
            alertes.append(f"⚠️ HTA sévère : PA {req.pas}/{req.pad} mmHg")
        else:
            observations.append(f"✅ PA correcte : {req.pas}/{req.pad} mmHg — PAM {pam} mmHg")

    # ── Respiratoire ──────────────────────────────────────────
    if req.spo2 is not None:
        if req.spo2 < 85:
            alertes.append(f"🚨 Hypoxémie critique : SpO2 {req.spo2}% (<85%)")
            urgences_detectees.append("Hypoxémie critique")
        elif req.spo2 < 92:
            alertes.append(f"⚠️ Hypoxémie : SpO2 {req.spo2}% (<92%)")
        else:
            observations.append(f"✅ SpO2 correcte : {req.spo2}%")

    if req.fr is not None:
        if req.fr > 30:
            alertes.append(f"🚨 Polypnée sévère : FR {req.fr}/min")
            urgences_detectees.append("Détresse respiratoire")
        elif req.fr > 20:
            alertes.append(f"⚠️ Tachypnée : FR {req.fr}/min")
        elif req.fr < 8:
            alertes.append(f"🚨 Bradypnée critique : FR {req.fr}/min — Risque d'apnée")
            urgences_detectees.append("Bradypnée critique")
        else:
            observations.append(f"✅ FR normale : {req.fr}/min")

    # Rapport P/F
    if req.po2 is not None and req.fio2 is not None and req.fio2 > 0:
        pf = round(req.po2 / req.fio2, 0)
        scores["Rapport P/F"] = f"{pf} mmHg"
        if pf < 100:
            alertes.append(f"🚨 SDRA sévère : P/F = {pf} (<100)")
            urgences_detectees.append("SDRA sévère — Ventilation protectrice urgente")
        elif pf < 200:
            alertes.append(f"⚠️ SDRA modéré : P/F = {pf} (100-200)")
        elif pf < 300:
            alertes.append(f"⚠️ SDRA léger : P/F = {pf} (200-300)")

    # Gaz du sang
    if req.ph is not None:
        if req.ph < 7.1:
            alertes.append(f"🚨 Acidose sévère : pH {req.ph} (<7.1)")
            urgences_detectees.append("Acidose sévère")
        elif req.ph < 7.35:
            alertes.append(f"⚠️ Acidose : pH {req.ph}")
        elif req.ph > 7.55:
            alertes.append(f"⚠️ Alcalose : pH {req.ph}")

    # ── Neurologique ──────────────────────────────────────────
    if req.glasgow is not None:
        scores["Glasgow"] = req.glasgow
        if req.glasgow <= 8:
            alertes.append(f"🚨 Coma : Glasgow {req.glasgow}/15 (≤8) — Intubation indiquée")
            urgences_detectees.append("Coma — Protection voies aériennes")
        elif req.glasgow < 13:
            alertes.append(f"⚠️ Conscience altérée : Glasgow {req.glasgow}/15")
        else:
            observations.append(f"✅ Conscience conservée : Glasgow {req.glasgow}/15")

    # ── Température ──────────────────────────────────────────
    if req.temperature is not None:
        if req.temperature > 39.5:
            alertes.append(f"⚠️ Hyperthermie : {req.temperature}°C")
        elif req.temperature > 38.3:
            alertes.append(f"⚠️ Fièvre : {req.temperature}°C")
        elif req.temperature < 36.0:
            alertes.append(f"⚠️ Hypothermie : {req.temperature}°C")
        else:
            observations.append(f"✅ Température normale : {req.temperature}°C")

    # ── Rénal ────────────────────────────────────────────────
    if req.diurese is not None:
        if req.diurese < 0.5 and req.poids:
            mL_kg_h = round(req.diurese / req.poids, 2)
            if mL_kg_h < 0.3:
                alertes.append(f"🚨 Oligurie sévère : {req.diurese} mL/h ({mL_kg_h} mL/kg/h < 0.3)")
                urgences_detectees.append("Oligurie / IRA possible")
            else:
                alertes.append(f"⚠️ Oligurie : {req.diurese} mL/h ({mL_kg_h} mL/kg/h)")

    if req.creatinine is not None:
        if req.creatinine > 300:
            alertes.append(f"🚨 IRA sévère : Créatinine {req.creatinine} µmol/L (>300)")
        elif req.creatinine > 150:
            alertes.append(f"⚠️ IRA modérée : Créatinine {req.creatinine} µmol/L")

    # ── Biologie ──────────────────────────────────────────────
    if req.lactates is not None:
        if req.lactates > 4:
            alertes.append(f"🚨 Hyperlactataémie sévère : {req.lactates} mmol/L (>4) — Choc circulatoire")
            urgences_detectees.append("Hyperlactataémie — Choc")
        elif req.lactates > 2:
            alertes.append(f"⚠️ Lactates élevés : {req.lactates} mmol/L (>2)")

    if req.potassium is not None:
        if req.potassium > 6.0:
            alertes.append(f"🚨 Hyperkaliémie sévère : K+ {req.potassium} mmol/L (>6.0) — Risque arrêt cardiaque")
            urgences_detectees.append("Hyperkaliémie sévère")
        elif req.potassium > 5.5:
            alertes.append(f"⚠️ Hyperkaliémie modérée : K+ {req.potassium} mmol/L")
        elif req.potassium < 3.0:
            alertes.append(f"⚠️ Hypokaliémie sévère : K+ {req.potassium} mmol/L")
        elif req.potassium < 3.5:
            alertes.append(f"⚠️ Hypokaliémie : K+ {req.potassium} mmol/L")

    if req.sodium is not None:
        if req.sodium < 120:
            alertes.append(f"🚨 Hyponatrémie sévère : Na+ {req.sodium} mmol/L (<120)")
            urgences_detectees.append("Hyponatrémie sévère")
        elif req.sodium < 130:
            alertes.append(f"⚠️ Hyponatrémie modérée : Na+ {req.sodium} mmol/L")
        elif req.sodium > 155:
            alertes.append(f"⚠️ Hypernatrémie : Na+ {req.sodium} mmol/L")

    if req.glycemie is not None:
        if req.glycemie < 2.8:
            alertes.append(f"🚨 Hypoglycémie critique : {req.glycemie} mmol/L (<2.8)")
            urgences_detectees.append("Hypoglycémie critique")
        elif req.glycemie < 3.9:
            alertes.append(f"⚠️ Hypoglycémie : {req.glycemie} mmol/L")
        elif req.glycemie > 11.1:
            alertes.append(f"⚠️ Hyperglycémie : {req.glycemie} mmol/L")

    if req.hb is not None:
        if req.hb < 7.0:
            alertes.append(f"🚨 Anémie sévère : Hb {req.hb} g/dL (<7.0) — Transfusion indiquée")
        elif req.hb < 8.0:
            alertes.append(f"⚠️ Anémie modérée : Hb {req.hb} g/dL")

    if req.plaquettes is not None:
        if req.plaquettes < 20:
            alertes.append(f"🚨 Thrombopénie sévère : {req.plaquettes} G/L — Risque hémorragique majeur")
        elif req.plaquettes < 50:
            alertes.append(f"⚠️ Thrombopénie : {req.plaquettes} G/L")

    # ── Score SOFA simplifié ──────────────────────────────────
    sofa = 0
    if pam is not None and pam < 65: sofa += 3
    elif req.fc is not None and req.fc > 100: sofa += 1
    if req.glasgow is not None:
        if req.glasgow <= 5: sofa += 4
        elif req.glasgow <= 9: sofa += 3
        elif req.glasgow <= 12: sofa += 2
        elif req.glasgow < 15: sofa += 1
    if req.creatinine is not None:
        if req.creatinine > 440: sofa += 4
        elif req.creatinine > 300: sofa += 3
        elif req.creatinine > 170: sofa += 2
        elif req.creatinine > 110: sofa += 1
    if req.plaquettes is not None:
        if req.plaquettes < 20: sofa += 4
        elif req.plaquettes < 50: sofa += 3
        elif req.plaquettes < 100: sofa += 2
        elif req.plaquettes < 150: sofa += 1
    pf_val = None
    if req.po2 is not None and req.fio2 and req.fio2 > 0:
        pf_val = req.po2 / req.fio2
    if pf_val:
        if pf_val < 100: sofa += 4
        elif pf_val < 200: sofa += 3
        elif pf_val < 300: sofa += 2
        elif pf_val < 400: sofa += 1

    scores["SOFA estimé"] = f"{sofa}/24 — {'Critique (mortalité >50%)' if sofa >= 11 else 'Sévère' if sofa >= 7 else 'Modéré' if sofa >= 3 else 'Léger'}"

    return {
        "alertes": alertes,
        "observations": observations,
        "scores": scores,
        "urgences_detectees": urgences_detectees,
        "niveau_alerte": "CRITIQUE" if any("🚨" in a for a in alertes) else "ATTENTION" if alertes else "NORMAL"
    }

# ══════════════════════════════════════════════════════════════
#  CONSTRUCTION DES MESSAGES POUR LE LLM
# ══════════════════════════════════════════════════════════════

def build_messages(message: str, history: list, context_extra: str = "") -> list:
    """Construit la liste des messages pour l'API LLM."""
    enrichissement = enrichir_contexte(message)

    messages = [{"role": "system", "content": SYSTEM_PROMPT_MEDECIN}]

    # Historique (max 8 échanges pour garder le contexte pertinent)
    for h in history[-8:]:
        messages.append({"role": h.role, "content": h.content})

    # Message utilisateur avec enrichissement
    user_content = message
    if enrichissement or context_extra:
        user_content = f"{message}\n\n{enrichissement}{context_extra}"

    messages.append({"role": "user", "content": user_content})
    return messages

# ══════════════════════════════════════════════════════════════
#  ENDPOINTS API
# ══════════════════════════════════════════════════════════════

@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Chat médical professionnel avec streaming SSE.
    Utilise Ollama (rea-medical) ou Claude API.
    """
    # Contexte patient si fourni
    patient_ctx = ""
    if req.patient_context:
        patient_ctx = f"\n\n[CONTEXTE PATIENT]\n{json.dumps(req.patient_context, ensure_ascii=False, indent=2)}"

    messages = build_messages(req.message, req.history, patient_ctx)

    has_api_key = bool(ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith("sk-ant-METS"))

    async def generate():
        model_name = None

        # Essayer Ollama d'abord
        model_name = await get_best_model()

        if model_name:
            yield f"data: {json.dumps({'type':'status','text':f'🤖 {model_name}...'})}\n\n"
            yield f"data: {json.dumps({'type':'start'})}\n\n"
            async for token in stream_ollama(messages, model_name):
                yield f"data: {json.dumps({'type':'delta','text':token})}\n\n"
            yield f"data: {json.dumps({'type':'done','model':model_name})}\n\n"
            return

        # Fallback Claude API
        if has_api_key:
            yield f"data: {json.dumps({'type':'status','text':'☁️ Claude API...'})}\n\n"
            yield f"data: {json.dumps({'type':'start'})}\n\n"
            claude_msgs = [m for m in messages if m["role"] != "system"]
            system_txt = SYSTEM_PROMPT_MEDECIN
            async for token in stream_claude(claude_msgs, system_txt):
                yield f"data: {json.dumps({'type':'delta','text':token})}\n\n"
            yield f"data: {json.dumps({'type':'done','model':'claude-haiku'})}\n\n"
            return

        # Aucun modèle disponible
        yield f"data: {json.dumps({'type':'start'})}\n\n"
        msg = ("⚠️ **Aucun modèle IA disponible**\n\n"
               "**Option 1 — Ollama (recommandé) :**\n"
               "```\nollama run rea-medical\n```\n\n"
               "**Option 2 — Claude API :**\n"
               "Ajoutez votre clé dans `backend/.env` :\n"
               "`ANTHROPIC_API_KEY=sk-ant-votre-cle`\n\n"
               "Redémarrez ensuite avec `LANCER_IA_MEDICALE.bat`")
        yield f"data: {json.dumps({'type':'delta','text':msg})}\n\n"
        yield f"data: {json.dumps({'type':'done','model':'offline'})}\n\n"

    if req.stream:
        return StreamingResponse(generate(), media_type="text/event-stream",
                                  headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})

    # Non-streaming
    model_name = await get_best_model()
    if model_name:
        response = await generate_ollama(messages, model_name)
        return {"answer": response, "model": model_name}
    raise HTTPException(503, "Aucun modèle disponible")


@app.post("/api/vitals")
async def analyze_vitals(req: VitalsAnalysisRequest):
    """
    Analyse clinique complète des signes vitaux et biologiques.
    Calcule SOFA, détecte urgences, génère recommandations IA.
    """
    analyse = analyser_vitaux(req)

    # Construire le prompt pour l'IA
    vitaux_text = []
    for field, val in req.dict(exclude_none=True, exclude={"commentaire", "poids"}).items():
        vitaux_text.append(f"{field.upper()}: {val}")

    prompt = f"""Voici les signes vitaux d'un patient de {req.poids} kg :
{chr(10).join(vitaux_text)}

Alertes détectées : {', '.join(analyse['urgences_detectees']) if analyse['urgences_detectees'] else 'Aucune urgence immédiate'}
SOFA estimé : {analyse['scores'].get('SOFA estimé', 'N/D')}
{('Commentaire médecin : ' + req.commentaire) if req.commentaire else ''}

Donne une analyse clinique structurée avec :
1. Interprétation globale (2-3 lignes)
2. Problèmes prioritaires (par ordre d'urgence)
3. Recommandations immédiates
4. Surveillance proposée"""

    messages = build_messages(prompt, [])
    model_name = await get_best_model()

    ai_analysis = ""
    if model_name:
        ai_analysis = await generate_ollama(messages, model_name)

    return {
        "analyse_automatique": analyse,
        "analyse_ia": ai_analysis,
        "model_used": model_name or "offline"
    }


@app.post("/api/urgence")
async def urgence_consultation(body: dict):
    """
    Consultation urgente — réponse rapide pour situation critique.
    Priorité absolue aux recommandations immédiates.
    """
    situation = body.get("situation", "")
    if not situation:
        raise HTTPException(400, "Champ 'situation' requis")

    prompt = f"""🚨 URGENCE MÉDICALE : {situation}

Donne IMMÉDIATEMENT en priorité :
1. CONDUITE À TENIR (3-5 étapes numérotées)
2. MÉDICAMENTS avec doses précises
3. SURVEILLANCE immédiate
4. QUAND appeler le senior / réanimer"""

    messages = build_messages(prompt, [])
    model_name = await get_best_model()

    if not model_name:
        raise HTTPException(503, "Modèle IA non disponible — Appelez le senior")

    # Réponse rapide non-streaming pour urgence
    response = await generate_ollama(messages, model_name)
    return {
        "situation": situation,
        "conduite_a_tenir": response,
        "model": model_name,
        "timestamp": time.strftime("%H:%M:%S")
    }


@app.get("/api/drug/{nom}")
async def drug_info(nom: str, poids: float = 70.0):
    """
    Informations complètes sur un médicament REA.
    Retourne dosages (adaptés au poids), CI, interactions, antidote.
    """
    if not KNOWLEDGE_LOADED:
        raise HTTPException(503, "Base de médicaments non chargée")

    nom_norm = _norm(nom.replace("-", " "))
    found = None
    for key, info in MEDICAMENTS.items():
        if _norm(key.replace("_", " ")) in nom_norm or nom_norm in _norm(key.replace("_", " ")):
            found = {"nom": key, **info}
            break

    if not found:
        return {"erreur": f"Médicament '{nom}' non trouvé",
                "disponibles": list(MEDICAMENTS.keys())}

    # Calculer les doses selon le poids
    doses_calculees = {}
    if "dosage_adulte" in found:
        for voie, dose_str in found["dosage_adulte"].items():
            # Extraire les valeurs numériques mg/kg ou µg/kg
            nums = re.findall(r"(\d+\.?\d*)[–-](\d+\.?\d*)\s*(?:µg|mg)/kg", dose_str)
            if nums:
                lo, hi = float(nums[0][0]), float(nums[0][1])
                unit = "µg" if "µg" in dose_str else "mg"
                doses_calculees[voie] = f"{round(lo*poids,1)}–{round(hi*poids,1)} {unit} (pour {poids} kg)"

    return {
        **found,
        "doses_calculees_patient": doses_calculees if doses_calculees else "Calcul non applicable",
        "poids_patient": poids
    }


@app.post("/api/protocol")
async def get_protocol(body: dict):
    """Récupère un protocole REA avec adaptation IA."""
    nom = body.get("nom", "")
    if not KNOWLEDGE_LOADED:
        raise HTTPException(503, "Protocoles non chargés")

    proto = PROTOCOLES.get(nom)
    if not proto:
        return {
            "erreur": f"Protocole '{nom}' non trouvé",
            "disponibles": list(PROTOCOLES.keys())
        }
    return proto


@app.get("/api/disease/{nom}")
async def get_disease(nom: str):
    """Informations sur une maladie : symptômes, examens, traitement."""
    if not EXTENDED_LOADED:
        raise HTTPException(503, "Base étendue non chargée")
    nom_norm = _norm(nom.replace("-", " ").replace("_", " "))
    for key, info in MALADIES.items():
        if _norm(key.replace("_", " ")) in nom_norm or nom_norm in _norm(key.replace("_", " ")):
            return info
    return {"erreur": f"Maladie '{nom}' non trouvée",
            "disponibles": list(MALADIES.keys())}


@app.get("/api/symptom/{nom}")
async def get_symptom(nom: str):
    """Approche diagnostique d'un symptôme."""
    if not EXTENDED_LOADED:
        raise HTTPException(503, "Base étendue non chargée")
    nom_norm = _norm(nom.replace("-", " "))
    for key, info in SYMPTOMES.items():
        if _norm(key) in nom_norm or nom_norm in _norm(key):
            return info
    return {"erreur": f"Symptôme '{nom}' non trouvé",
            "disponibles": list(SYMPTOMES.keys())}


@app.get("/api/exam/{nom}")
async def get_exam(nom: str):
    """Interprétation d'un examen complémentaire."""
    if not EXTENDED_LOADED:
        raise HTTPException(503, "Base étendue non chargée")
    nom_norm = _norm(nom.replace("-", " "))
    for key, info in EXAMENS.items():
        if _norm(key) in nom_norm or nom_norm in _norm(key):
            return info
    return {"erreur": f"Examen '{nom}' non trouvé",
            "disponibles": list(EXAMENS.keys())}


@app.get("/api/search")
async def search_all(q: str):
    """
    Recherche globale dans toute la base médicale :
    médicaments, maladies, symptômes, examens, protocoles.
    """
    t = _norm(q)
    results = {"medicaments": [], "maladies": [], "symptomes": [], "examens": [], "protocoles": []}

    if KNOWLEDGE_LOADED:
        for nom in MEDICAMENTS:
            if t in _norm(nom.replace("_", " ")):
                results["medicaments"].append(nom)
        for nom in PROTOCOLES:
            if t in _norm(nom.replace("_", " ")):
                results["protocoles"].append(nom)

    if EXTENDED_LOADED:
        for nom, info in MALADIES.items():
            titre = _norm(info.get("titre", nom))
            if t in _norm(nom) or t in titre:
                results["maladies"].append({"id": nom, "titre": info.get("titre", nom)})
        for nom in SYMPTOMES:
            if t in _norm(nom):
                results["symptomes"].append(nom)
        for nom in EXAMENS:
            if t in _norm(nom):
                results["examens"].append(nom)

    total = sum(len(v) for v in results.values())
    return {"query": q, "total": total, "results": results}


@app.get("/api/models")
async def list_models():
    """Liste les modèles IA disponibles avec leur statut."""
    active = await get_best_model()
    models = []

    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            for m in resp.json().get("models", []):
                models.append({
                    "name": m["name"],
                    "size": m.get("size", 0),
                    "active": m["name"] == active
                })
    except:
        pass

    return {
        "ollama_running": bool(models),
        "active_model": active,
        "available_models": models,
        "claude_api": bool(ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith("sk-ant-METS")),
        "knowledge_base": KNOWLEDGE_LOADED
    }


@app.get("/health")
async def health():
    active = await get_best_model()
    return {
        "status": "ok",
        "service": "Assistant IA Médical Professionnel",
        "version": "3.0",
        "modele_actif": active or "offline",
        "base_medicaments": len(MEDICAMENTS) if KNOWLEDGE_LOADED else 0,
        "protocoles": len(PROTOCOLES) if KNOWLEDGE_LOADED else 0,
        "urgences": len(URGENCES) if KNOWLEDGE_LOADED else 0,
        "maladies": len(MALADIES) if EXTENDED_LOADED else 0,
        "symptomes": len(SYMPTOMES) if EXTENDED_LOADED else 0,
        "examens": len(EXAMENS) if EXTENDED_LOADED else 0,
        "claude_api": bool(ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith("sk-ant-METS")),
        "port": 8085
    }


# ══════════════════════════════════════════════════════════════
#  DÉMARRAGE
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import uvicorn
    sep = "=" * 56
    print(sep)
    print("  ASSISTANT IA MEDICAL PROFESSIONNEL -- REA v3.0")
    print(sep)
    print(f"  Medicaments  : {len(MEDICAMENTS) if KNOWLEDGE_LOADED else 'NON CHARGE'}")
    print(f"  Protocoles   : {len(PROTOCOLES) if KNOWLEDGE_LOADED else 'NON CHARGE'}")
    print(f"  Urgences     : {len(URGENCES) if KNOWLEDGE_LOADED else 'NON CHARGE'}")
    print(f"  Maladies     : {len(MALADIES) if EXTENDED_LOADED else 'NON CHARGE'}")
    print(f"  Examens      : {len(EXAMENS) if EXTENDED_LOADED else 'NON CHARGE'}")
    print(f"  Symptomes    : {len(SYMPTOMES) if EXTENDED_LOADED else 'NON CHARGE'}")
    print(f"  Claude API   : {'OK' if ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith('sk-ant-METS') else 'NON CONFIGUREE'}")
    print(sep)
    print("  Endpoints:")
    print("  POST /api/chat       -- Chat medical (streaming)")
    print("  POST /api/vitals     -- Analyse signes vitaux")
    print("  POST /api/urgence    -- Urgence medicale")
    print("  GET  /api/drug/{nom} -- Info medicament")
    print("  GET  /api/disease/   -- Maladies")
    print("  GET  /api/symptom/   -- Symptomes")
    print("  GET  /api/exam/      -- Examens complementaires")
    print("  GET  /api/search?q=  -- Recherche globale")
    print("  GET  /health         -- Statut du service")
    print(f"  URL  : http://localhost:8085")
    print(f"  Docs : http://localhost:8085/docs")
    print(sep)
    uvicorn.run(app, host="0.0.0.0", port=8085)
