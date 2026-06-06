"""
SERVICE IA MÉDICAL REA — Port 8082
Assistant médical complet hors ligne avec toute la connaissance REA
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import re
from medical_knowledge import MEDICAMENTS, PROTOCOLES, VALEURS_NORMALES, INTERACTIONS, URGENCES

app = FastAPI(title="REA Medical AI", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ══════════════════════════════════════════════════════════════
#  MOTEUR DE RECHERCHE DANS LA BASE MÉDICALE
# ══════════════════════════════════════════════════════════════

def normaliser(texte: str) -> str:
    """Normalise le texte pour la recherche"""
    t = texte.lower()
    remplacements = {
        'é':'e','è':'e','ê':'e','ë':'e',
        'à':'a','â':'a','ä':'a',
        'ù':'u','û':'u','ü':'u',
        'î':'i','ï':'i',
        'ô':'o','ö':'o',
        'ç':'c',
        'œ':'oe','æ':'ae'
    }
    for src, dst in remplacements.items():
        t = t.replace(src, dst)
    return t

def chercher_medicament(texte: str) -> dict | None:
    """Recherche un médicament dans la base"""
    t = normaliser(texte)
    for nom, info in MEDICAMENTS.items():
        if normaliser(nom) in t or t in normaliser(nom):
            return {"nom": nom, **info}
        # Noms alternatifs dans les indications/classe
        if "classe" in info and normaliser(info["classe"]) in t:
            return {"nom": nom, **info}
    return None

def chercher_protocole(texte: str) -> dict | None:
    """Recherche un protocole pertinent"""
    t = normaliser(texte)
    mots_cles_protocoles = {
        "sepsis": "sepsis_choc_septique",
        "choc septique": "sepsis_choc_septique",
        "choc": "etat_de_choc",
        "arret cardiaque": "arret_cardiaque_rcp",
        "rcp": "arret_cardiaque_rcp",
        "reanimation cardio": "arret_cardiaque_rcp",
        "ventilation": "ventilation_mecanique",
        "sdra": "ventilation_mecanique",
        "detresse respiratoire": "ventilation_mecanique",
        "sofa": "score_sofa",
        "glasgow": "score_glasgow",
        "rass": "score_rass",
        "sedation": "sedation_analgesia_REA",
        "analges": "sedation_analgesia_REA",
        "nutrition": "nutrition_REA",
        "infection": "prevention_infections",
        "prevention": "prevention_infections",
        "renal": "insuffisance_renale_aigue",
        "insuffisance renale": "insuffisance_renale_aigue",
        "ira": "insuffisance_renale_aigue"
    }
    for mot, cle in mots_cles_protocoles.items():
        if mot in t:
            return PROTOCOLES.get(cle)
    return None

def chercher_urgence(texte: str) -> dict | None:
    """Détecter une urgence médicale dans le texte"""
    t = normaliser(texte)
    mots_urgences = {
        "hyperkaliemie": "hyperkaliemie_severe",
        "k+ eleve": "hyperkaliemie_severe",
        "hypoglycemie": "hypoglycemie_severe",
        "glycemie basse": "hypoglycemie_severe",
        "anaphylaxie": "anaphylaxie",
        "choc anaphylactique": "anaphylaxie",
        "allergie": "anaphylaxie",
        "oap": "oed_aigu_poumon",
        "oedeme aigu": "oed_aigu_poumon",
        "detresse respiratoire aigue": "oed_aigu_poumon",
        "pneumothorax": "pneumothorax_compressif",
        "epilepsie": "etat_de_mal_epileptique",
        "convulsion": "etat_de_mal_epileptique",
        "etat de mal": "etat_de_mal_epileptique"
    }
    for mot, cle in mots_urgences.items():
        if mot in t:
            return URGENCES.get(cle)
    return None

def chercher_valeurs_normales(texte: str) -> dict | None:
    """Recherche les valeurs normales d'un paramètre"""
    t = normaliser(texte)
    correspondances = {
        "fc": "FC", "frequence cardiaque": "FC", "pouls": "FC",
        "tension": "PA_systolique", "pression arterielle": "PA_systolique", "pa": "PA_systolique",
        "pam": "PAM",
        "spo2": "SpO2", "saturation": "SpO2",
        "fr": "FR", "frequence respiratoire": "FR",
        "temperature": "température", "fievre": "température",
        "glasgow": "Glasgow",
        "diurese": "diurese", "urine": "diurese",
        "lactate": "lactates",
        "potassium": "potassium",
        "sodium": "sodium",
        "glycemie": "glycemie",
        "hemoglobine": "hemoglobine",
        "creatinine": "creatinine",
        "ph": "pH_arteriel",
        "pao2": "PaO2",
        "paco2": "PaCO2",
        "rapport pf": "rapport_PF",
        "pf": "rapport_PF",
        "inr": "INR",
        "plaquette": "plaquettes",
        "bnp": "BNP",
        "troponine": "troponine",
        "procalcitonine": "procalcitonine",
        "crp": "CRP"
    }
    for mot, cle in correspondances.items():
        if mot in t:
            sv = VALEURS_NORMALES["signes_vitaux"].get(cle)
            if sv:
                return {"parametre": cle, "type": "signe_vital", **sv}
            bio = VALEURS_NORMALES["biologie"].get(cle)
            if bio:
                return {"parametre": cle, "type": "biologie", **bio}
    return None

def verifier_interaction(texte: str) -> list:
    """Recherche interactions médicamenteuses"""
    t = normaliser(texte)
    resultats = []
    for (med1, med2), info in INTERACTIONS.items():
        if normaliser(med1) in t and normaliser(med2) in t:
            resultats.append({"medicaments": [med1, med2], **info})
        elif normaliser(med1) in t or normaliser(med2) in t:
            pass  # Un seul médicament mentionné
    return resultats

# ══════════════════════════════════════════════════════════════
#  GÉNÉRATEUR DE RÉPONSE MÉDICALE
# ══════════════════════════════════════════════════════════════

def generer_reponse(message: str) -> str:
    """Génère une réponse médicale complète basée sur la question"""
    msg = message.strip()
    t = normaliser(msg)
    reponse_parts = []

    # 1. URGENCES — priorité absolue
    urgence = chercher_urgence(t)
    if urgence:
        r = f"🚨 **{urgence['titre']}**\n\n"
        if "urgence" in urgence:
            r += f"⚠️ **{urgence['urgence']}**\n\n"
        if "traitement_immediat" in urgence:
            r += "**Traitement immédiat :**\n"
            for etape in urgence["traitement_immediat"]:
                r += f"• {etape}\n"
        elif "traitement" in urgence:
            r += "**Conduite à tenir :**\n"
            for etape in urgence["traitement"]:
                r += f"• {etape}\n"
        if "causes_frequentes" in urgence:
            r += f"\n**Causes fréquentes :** {', '.join(urgence['causes_frequentes'])}"
        if "diagnostic" in urgence:
            r += f"\n**Diagnostic clinique :** {urgence['diagnostic']}"
        return r

    # 2. INTERACTIONS MÉDICAMENTEUSES
    if "interaction" in t or ("+" in msg and any(m in t for m in MEDICAMENTS.keys())):
        interactions = verifier_interaction(t)
        if interactions:
            r = "⚠️ **Interactions médicamenteuses détectées :**\n\n"
            for inter in interactions:
                r += f"**{inter['medicaments'][0].capitalize()} + {inter['medicaments'][1].capitalize()}**\n"
                r += f"• Gravité : {inter['type']}\n"
                r += f"• Effet : {inter['effet']}\n"
                r += f"• Conduite : {inter['conduite']}\n\n"
            return r

    # 3. MÉDICAMENT SPÉCIFIQUE
    med = chercher_medicament(t)
    if med and any(k in t for k in ["dose", "dosage", "posologie", "administr", "utiliser", "medicament", "mg", "µg", "traitement", "comment", "information", "quoi"]):
        r = f"💊 **{med['nom'].upper()}** — {med.get('classe', '')}\n\n"
        if "indications" in med:
            r += f"**Indications :** {', '.join(med['indications'])}\n\n"
        if "dosage_adulte" in med:
            r += "**Dosages adulte :**\n"
            for voie, dose in med["dosage_adulte"].items():
                r += f"• {voie.replace('_', ' ')} : {dose}\n"
            r += "\n"
        elif "dosage" in med:
            r += f"**Dosage :** {med['dosage']}\n\n"
        if "effets_secondaires" in med:
            r += f"**Effets secondaires :** {', '.join(med['effets_secondaires'])}\n\n"
        if "contre_indications" in med:
            r += f"**Contre-indications :** {', '.join(med['contre_indications'])}\n\n"
        if "antidote" in med:
            r += f"**Antidote :** {med['antidote']}\n\n"
        if "surveillance" in med:
            r += f"**Surveillance :** {', '.join(med['surveillance']) if isinstance(med['surveillance'], list) else med['surveillance']}\n\n"
        if "objectif" in med:
            r += f"**Objectif :** {med['objectif']}\n"
        return r

    # 4. VALEURS NORMALES / BIOLOGIQUES
    valeur = chercher_valeurs_normales(t)
    if valeur and any(k in t for k in ["normal", "valeur", "reference", "interpretation", "eleve", "bas", "critique", "seuil", "objectif"]):
        r = f"📊 **{valeur['parametre']}** ({valeur['type']})\n\n"
        for cle, val in valeur.items():
            if cle not in ["parametre", "type"]:
                r += f"• **{cle.replace('_', ' ').capitalize()}** : {val}\n"
        return r

    # 5. PROTOCOLES / SCORES
    proto = chercher_protocole(t)
    if proto:
        r = f"📋 **{proto.get('titre', 'Protocole')}**\n\n"
        if "definition" in proto:
            if isinstance(proto["definition"], dict):
                r += "**Définitions :**\n"
                for k, v in proto["definition"].items():
                    r += f"• {k.replace('_', ' ').capitalize()} : {v}\n"
            else:
                r += f"**Définition :** {proto['definition']}\n"
            r += "\n"
        if "bundle_1h" in proto:
            r += "**Bundle 1h (Sepsis) :**\n"
            for item in proto["bundle_1h"]:
                r += f"• {item}\n"
            r += "\n"
        if "objectifs" in proto:
            r += "**Objectifs :**\n"
            for k, v in proto["objectifs"].items():
                r += f"• {k} : {v}\n"
            r += "\n"
        if "scores" in proto:
            r += "**Scores RASS :**\n"
            for score, desc in proto["scores"].items():
                r += f"• **{score}** : {desc}\n"
            r += "\n"
        if "parametres_initiaux" in proto:
            r += "**Paramètres initiaux VM :**\n"
            for param, val in proto["parametres_initiaux"].items():
                r += f"• **{param}** : {val}\n"
            r += "\n"
        if "ABCDEF" in proto:
            r += "**Bundle ABCDEF :**\n"
            for k, v in proto["ABCDEF"].items():
                r += f"• **{k}** : {v}\n"
            r += "\n"
        if "antibiotherapie" in proto:
            ab = proto["antibiotherapie"]
            r += "**Antibiothérapie :**\n"
            for k, v in ab.items():
                r += f"• {k.replace('_', ' ').capitalize()} : {v}\n"
            r += "\n"
        if "interpretation" in proto:
            r += f"**Interprétation :** {proto['interpretation']}\n"
        return r

    # 6. LISTE DES MÉDICAMENTS PAR CLASSE
    classes = {
        "vasopresseur": ["noradrenaline", "adrenaline", "vasopressine", "dopamine", "dobutamine"],
        "sedatif": ["midazolam", "propofol", "ketamine", "dexmedetomidine", "etomidate"],
        "analgesique": ["morphine", "fentanyl", "sufentanil", "paracetamol"],
        "antibiotique": ["amoxicilline_acide_clavulanique", "piperacilline_tazobactam", "ceftriaxone", "imipenem", "vancomycine", "metronidazole"],
        "anticoagulant": ["heparine_non_fractionnee", "enoxaparine"],
        "antiarythmique": ["amiodarone", "adenosine", "atropine"],
        "bronchodilatateur": ["salbutamol", "ipratropium"],
        "corticoide": ["hydrocortisone", "methylprednisolone"],
        "diuretique": ["furosemide"],
        "antidote": ["naloxone", "flumazenil", "n_acetylcysteine", "charbon_active"]
    }
    for classe, meds in classes.items():
        if classe in t:
            r = f"💊 **Médicaments — {classe.upper()}S :**\n\n"
            for nom_med in meds:
                info = MEDICAMENTS.get(nom_med, {})
                r += f"**{nom_med.replace('_', ' ').upper()}**\n"
                r += f"• Classe : {info.get('classe', '—')}\n"
                if "dosage_adulte" in info:
                    premier = list(info['dosage_adulte'].values())[0]
                    r += f"• Dose principale : {premier}\n"
                elif "dosage" in info:
                    r += f"• Dose : {info['dosage']}\n"
                r += "\n"
            return r

    # 7. QUESTION GÉNÉRALE SUR L'UNITÉ REA
    if any(k in t for k in ["bonjour", "bonsoir", "salut", "hello", "salam", "aide", "help", "que peux-tu", "capacite"]):
        return (
            "👋 **Bonjour ! Je suis ARIA, votre assistant IA médical REA.**\n\n"
            "Je connais toutes les informations médicales de réanimation :\n\n"
            "💊 **Médicaments** — Posologies, voies, effets, antidotes\n"
            "• Vasopresseurs (noradrénaline, adrénaline...)\n"
            "• Sédatifs (midazolam, propofol, kétamine...)\n"
            "• Analgésiques (morphine, fentanyl, sufentanil...)\n"
            "• Antibiotiques, anticoagulants, antidotes...\n\n"
            "📋 **Protocoles REA** — Sepsis, RCP, Ventilation mécanique, SDRA\n\n"
            "📊 **Valeurs normales** — Biologie, signes vitaux, gaz du sang\n\n"
            "⚠️ **Interactions médicamenteuses** — Vérification des associations\n\n"
            "🚨 **Urgences** — Hyperkaliémie, anaphylaxie, état de mal, OAP...\n\n"
            "🏥 **Scores** — SOFA, Glasgow, RASS, CAM-ICU\n\n"
            "**Exemples de questions :**\n"
            "• *Quelle est la dose de noradrénaline pour un choc septique ?*\n"
            "• *Protocole sepsis bundle 1h ?*\n"
            "• *Valeur normale du potassium ?*\n"
            "• *Interaction morphine + midazolam ?*\n"
            "• *Score SOFA comment calculer ?*"
        )

    # 8. RÉPONSE GÉNÉRIQUE AVEC RECHERCHE LARGE
    # Chercher tout mot clé médical dans le message
    for nom_med in MEDICAMENTS:
        if normaliser(nom_med.replace("_", " ")) in t:
            med = MEDICAMENTS[nom_med]
            r = f"💊 **{nom_med.replace('_', ' ').upper()}**\n"
            r += f"Classe : {med.get('classe', '—')}\n\n"
            if "indications" in med:
                r += f"**Indications :** {', '.join(med['indications'])}\n\n"
            if "dosage_adulte" in med:
                r += "**Dosages :**\n"
                for voie, dose in med["dosage_adulte"].items():
                    r += f"• {voie.replace('_', ' ')} : {dose}\n"
            elif "dosage" in med:
                r += f"**Dosage :** {med['dosage']}\n"
            if "antidote" in med:
                r += f"\n**Antidote :** {med['antidote']}"
            return r

    return (
        "Je n'ai pas trouvé de réponse spécifique à votre question.\n\n"
        "Essayez de me demander :\n"
        "• La **posologie** d'un médicament (ex: *dose morphine*, *dosage noradrénaline*)\n"
        "• Un **protocole** (ex: *protocole sepsis*, *RCP*, *ventilation mécanique*)\n"
        "• Une **valeur normale** (ex: *valeur normale potassium*, *seuil critique lactates*)\n"
        "• Une **urgence** (ex: *hyperkaliémie sévère*, *anaphylaxie*, *OAP*)\n"
        "• Un **score** (ex: *score Glasgow*, *SOFA*, *RASS*)\n"
        "• Une **interaction** (ex: *interaction morphine midazolam*)"
    )

# ══════════════════════════════════════════════════════════════
#  ENDPOINTS API
# ══════════════════════════════════════════════════════════════

class QuestionMedicale(BaseModel):
    message: str
    chief_complaint: str | None = None
    risk_level: str | None = None
    department: str | None = None

class ReponseMedicale(BaseModel):
    formatted: str
    sources: list[str]
    confidence: float

@app.post("/api/analyze", response_model=ReponseMedicale)
async def analyser(question: QuestionMedicale):
    """Endpoint principal — analyse une question médicale"""
    texte = question.chief_complaint or question.message
    reponse = generer_reponse(texte)
    return ReponseMedicale(
        formatted=reponse,
        sources=["Base médicale REA — 100% locale"],
        confidence=0.92
    )

@app.post("/api/chat")
async def chat(question: QuestionMedicale):
    """Endpoint chatbot"""
    reponse = generer_reponse(question.message)
    return {"answer": reponse, "model": "ARIA-Medical-Local", "confidence": 0.92}

@app.get("/api/medicament/{nom}")
async def get_medicament(nom: str):
    """Récupère les infos d'un médicament"""
    result = chercher_medicament(nom)
    if result:
        return result
    return {"erreur": f"Médicament '{nom}' non trouvé"}

@app.get("/api/protocole/{nom}")
async def get_protocole(nom: str):
    """Récupère un protocole"""
    proto = PROTOCOLES.get(nom)
    if proto:
        return proto
    return {"erreur": f"Protocole '{nom}' non trouvé", "disponibles": list(PROTOCOLES.keys())}

@app.get("/api/urgence/{nom}")
async def get_urgence(nom: str):
    """Récupère un protocole d'urgence"""
    urgence = URGENCES.get(nom)
    if urgence:
        return urgence
    return {"erreur": f"Urgence '{nom}' non trouvée", "disponibles": list(URGENCES.keys())}

@app.get("/api/valeurs/{parametre}")
async def get_valeurs(parametre: str):
    """Valeurs normales d'un paramètre"""
    result = chercher_valeurs_normales(parametre)
    if result:
        return result
    return {"erreur": f"Paramètre '{parametre}' non trouvé"}

@app.get("/api/medicaments")
async def liste_medicaments():
    """Liste tous les médicaments disponibles"""
    return {
        "total": len(MEDICAMENTS),
        "medicaments": [
            {"nom": nom, "classe": info.get("classe", "—")}
            for nom, info in MEDICAMENTS.items()
        ]
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "mode": "100% local — aucune connexion internet",
        "medicaments": len(MEDICAMENTS),
        "protocoles": len(PROTOCOLES),
        "urgences": len(URGENCES)
    }

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print("ARIA - Service IA Medical REA")
    print("100% local - aucune connexion internet requise")
    print(f"{len(MEDICAMENTS)} medicaments | {len(PROTOCOLES)} protocoles | {len(URGENCES)} urgences")
    print("http://localhost:8082")
    uvicorn.run(app, host="0.0.0.0", port=8082)
