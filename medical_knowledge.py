"""
BASE DE CONNAISSANCES MÉDICALES REA
Contient toutes les informations médicales pour l'assistant IA hors ligne
"""

# ══════════════════════════════════════════════════════════════
#  MÉDICAMENTS REA — Dosages, voies, effets, antidotes
# ══════════════════════════════════════════════════════════════
MEDICAMENTS = {
    # ─── ANALGÉSIQUES & OPIOÏDES ───────────────────────────────
    "morphine": {
        "classe": "Opioïde analgésique",
        "indications": ["douleur aiguë sévère", "dyspnée en soins palliatifs", "infarctus du myocarde"],
        "dosage_adulte": {
            "IV": "2–5 mg toutes les 4h ou 1–4 mg/h en IVSE",
            "SC": "5–10 mg toutes les 4h",
            "titration": "Bolus 1–2 mg IV, renouvelables toutes les 5 min jusqu'à soulagement"
        },
        "effets_secondaires": ["dépression respiratoire", "hypotension", "nausées/vomissements", "constipation", "prurit", "rétention urinaire"],
        "contre_indications": ["allergie aux opioïdes", "dépression respiratoire sévère non assistée", "iléus paralytique"],
        "antidote": "Naloxone 0.4 mg IV (renouvelable toutes les 2–3 min, max 2 mg)",
        "surveillance": ["FR > 12/min", "SpO2 > 92%", "score de sédation", "douleur EVA"],
        "interactions": ["BZD (potentialisation sédation)", "IMAO (contre-indiqué)"]
    },
    "fentanyl": {
        "classe": "Opioïde puissant",
        "indications": ["analgésie peropératoire", "sédation-analgésie REA", "douleur chronique intense"],
        "dosage_adulte": {
            "IV_bolus": "25–100 µg IV lent",
            "IVSE": "25–200 µg/h selon douleur",
            "patch": "12–100 µg/h (résidu plasmatique 17h après retrait)"
        },
        "effets_secondaires": ["rigidité thoracique (injection rapide)", "dépression respiratoire", "bradycardie"],
        "contre_indications": ["dépression respiratoire non assistée", "IMAO dans les 14 jours"],
        "antidote": "Naloxone 0.4–2 mg IV",
        "puissance": "100× la morphine",
        "surveillance": ["FR", "SpO2", "Glasgow", "score CPOT en REA"]
    },
    "sufentanil": {
        "classe": "Opioïde très puissant",
        "indications": ["analgésie peropératoire", "sédation REA (IVSE)"],
        "dosage_adulte": {
            "IVSE_REA": "0.1–0.7 µg/kg/h"
        },
        "puissance": "1000× la morphine",
        "surveillance": ["RASS", "CPOT", "FR", "SpO2"]
    },

    # ─── SÉDATIFS & HYPNOTIQUES ────────────────────────────────
    "midazolam": {
        "classe": "Benzodiazépine sédatif",
        "indications": ["sédation REA", "prémédication", "état de mal épileptique", "sevrage alcoolique"],
        "dosage_adulte": {
            "sedation_REA": "0.02–0.1 mg/kg/h IVSE",
            "bolus_induction": "0.05–0.1 mg/kg IV lent",
            "etat_de_mal": "0.1–0.3 mg/kg IV puis 0.05–0.1 mg/kg/h"
        },
        "effets_secondaires": ["dépression respiratoire", "hypotension", "amnésie", "agitation paradoxale"],
        "contre_indications": ["myasthénie grave", "insuffisance respiratoire sévère non assistée", "glaucome angle fermé"],
        "antidote": "Flumazénil 0.2 mg IV (toutes les 60 s, max 1 mg)",
        "cible_REA": "RASS -2 à -3 (sédation modérée)",
        "sevrage": "Réduction progressive 10–25%/j pour éviter syndrome de sevrage"
    },
    "propofol": {
        "classe": "Anesthésique hypnotique intraveineux",
        "indications": ["sédation REA courte durée (< 72h)", "induction anesthésie", "sédation procédurale"],
        "dosage_adulte": {
            "sedation_REA": "0.3–4 mg/kg/h IVSE",
            "induction": "1.5–2.5 mg/kg IV lent"
        },
        "effets_secondaires": ["hypotension", "dépression myocardique", "douleur injection", "hypertriglycéridémie"],
        "contre_indications": ["allergie aux œufs/soja", "enfants < 16 ans en REA (risque PRIS)", "hyperlipidémie sévère"],
        "syndrome_PRIS": "Propofol Infusion Syndrome : acidose métabolique + insuffisance cardiaque + rhabdomyolyse (doses > 4 mg/kg/h > 48h)",
        "surveillance": ["triglycérides/48h", "RASS", "lactates", "ECG (si > 4 mg/kg/h)"],
        "apport_lipidique": "1.1 kcal/mL à prendre en compte dans nutrition"
    },
    "ketamine": {
        "classe": "Anesthésique dissociatif",
        "indications": ["induction séquence rapide (ISR)", "analgésie procédurale", "bronchospasme sévère", "état de choc (maintien PAS)"],
        "dosage_adulte": {
            "ISR": "1–2 mg/kg IV",
            "analgesie": "0.1–0.5 mg/kg IV",
            "sedation_IVSE": "0.1–0.5 mg/kg/h"
        },
        "avantages": ["maintient la PA", "bronchodilatateur", "analgésie profonde", "intubation difficile"],
        "effets_secondaires": ["hallucinations (prévention: midazolam 0.05 mg/kg)", "HTA", "tachycardie", "hypersialorrhée"],
        "contre_indications": ["HTA sévère non contrôlée", "HTIC", "pathologie psychiatrique instable"]
    },
    "dexmedetomidine": {
        "classe": "Alpha-2 agoniste sédatif",
        "indications": ["sédation légère REA (sevrage ventilation)", "agitation", "delirium REA"],
        "dosage_adulte": {
            "IVSE": "0.2–1.5 µg/kg/h (sans bolus de charge en REA)"
        },
        "avantages": ["pas de dépression respiratoire", "sédation titrée avec réveil facile", "réduit le delirium"],
        "effets_secondaires": ["bradycardie", "hypotension", "sécheresse buccale"],
        "contre_indications": ["BAV de haut degré", "bradycardie < 50/min"],
        "cible": "RASS 0 à -2"
    },
    "etomidate": {
        "classe": "Hypnotique imidazolé",
        "indications": ["induction ISR (patient instable hémodynamiquement)"],
        "dosage": "0.3 mg/kg IV",
        "avantages": ["stabilité hémodynamique", "pas d'histaminolibération"],
        "inconvenients": ["inhibition corticosurrénale (dose unique → pas de problème)", "myoclonies"],
        "contre_indications": ["insuffisance surrénalienne"]
    },

    # ─── VASOPRESSEURS & INOTROPES ─────────────────────────────
    "noradrenaline": {
        "classe": "Vasopresseur catécholamine (α1 > β1)",
        "indications": ["choc septique", "choc distributif", "hypotension réfractaire au remplissage"],
        "dosage_adulte": {
            "initiale": "0.05–0.1 µg/kg/min IVSE",
            "titration": "Paliers de 0.05 µg/kg/min toutes les 5–15 min",
            "max": "1–2 µg/kg/min (au-delà ajouter vasopressine)"
        },
        "objectif": "PAM > 65 mmHg (> 75 mmHg si HTA chronique ou neurolésion)",
        "voie": "VVC obligatoire (nécrose si extravasation)",
        "effets_secondaires": ["ischémie distale (doigts, intestin)", "arythmies", "HTA rebond"],
        "surveillance": ["PAM", "lactates", "débit urinaire", "marbrures", "extrémités"],
        "interactions": ["IMAO (crise hypertensive)", "halogénés (arythmies)"]
    },
    "adrenaline": {
        "classe": "Catécholamine (α + β)",
        "indications": ["arrêt cardiaque (ACR)", "anaphylaxie", "choc cardiogénique réfractaire", "bronchospasme sévère"],
        "dosage_adulte": {
            "ACR": "1 mg IV toutes les 3–5 min (RCP)",
            "anaphylaxie_IM": "0.3–0.5 mg IM (cuisse antérolatérale)",
            "choc": "0.01–1 µg/kg/min IVSE",
            "inhalation": "5 mg en nébulisation (œdème sous-glottique)"
        },
        "effets_secondaires": ["arythmies", "HTA", "tachycardie", "ischémie myocardique", "hyperlactatémie"],
        "surveillance": ["FC", "PA", "lactates", "ECG continu"]
    },
    "dopamine": {
        "classe": "Catécholamine précurseur",
        "dosage_adulte": {
            "faible": "1–5 µg/kg/min → effet dopaminergique (vasodilatation rénale, diurèse)",
            "moyen": "5–10 µg/kg/min → effet β1 (inotrope+)",
            "fort": "10–20 µg/kg/min → effet α1 (vasopresseur)"
        },
        "note": "Effet rénale à faible dose controversé — préférer Noradrénaline pour choc septique",
        "effets_secondaires": ["arythmies (fréquent)", "tachycardie", "nausées"]
    },
    "dobutamine": {
        "classe": "Catécholamine inotrope (β1 sélectif)",
        "indications": ["choc cardiogénique", "insuffisance cardiaque aiguë", "test de stress pharmacologique"],
        "dosage_adulte": "2.5–20 µg/kg/min IVSE",
        "effets_secondaires": ["tachycardie", "arythmies", "hypotension (vasodilatation β2)"],
        "objectif": "Index cardiaque > 2.2 L/min/m²",
        "surveillance": ["PA", "FC", "ECG", "lactates", "index cardiaque"]
    },
    "vasopressine": {
        "classe": "Hormone antidiurétique vasopresseur",
        "indications": ["choc septique réfractaire (addition à NA)", "arrêt cardiaque"],
        "dosage_adulte": {
            "choc": "0.01–0.04 UI/min IVSE (dose fixe, non titrée)",
            "ACR": "40 UI IV dose unique"
        },
        "avantages": ["épargne en noradrénaline", "pas d'arythmies"],
        "effets_secondaires": ["ischémie myocardique", "ischémie mésentérique", "hyponatrémie"],
        "voie": "VVC obligatoire"
    },
    "milrinone": {
        "classe": "Inhibiteur PDE3 inotrope-vasodilatateur",
        "indications": ["choc cardiogénique (surtout si tachycardie ou arythmies sous dobutamine)"],
        "dosage": "0.375–0.75 µg/kg/min IVSE (pas de bolus de charge)",
        "avantages": ["indépendant des récepteurs β (efficace si tachyphylaxie aux catécholamines)"],
        "effets_secondaires": ["hypotension", "arythmies ventriculaires", "thrombocytopénie"]
    },

    # ─── ANTIBIOTIQUES ─────────────────────────────────────────
    "amoxicilline_acide_clavulanique": {
        "classe": "Pénicilline + inhibiteur β-lactamase",
        "indications": ["pneumonie communautaire", "infections ORL", "infections cutanées", "péritonite légère"],
        "dosage_adulte": {
            "IV": "1 g/200 mg toutes les 8h (ou 2 g/200 mg toutes les 8h si sévère)",
            "PO": "1 g/125 mg 3×/jour"
        },
        "allergie": "Contre-indiqué si allergie pénicillines — tester céphalosporines (10% allergie croisée)"
    },
    "piperacilline_tazobactam": {
        "classe": "Pénicilline large spectre + inhibiteur β-lactamase",
        "indications": ["pneumonie nosocomiale", "sepsis sévère", "infection Pseudomonas", "péritonite"],
        "dosage_adulte": "4.5 g IV toutes les 6h (ou 4.5 g/8h)",
        "spectre": ["Gram+", "Gram-", "anaérobies", "Pseudomonas aeruginosa"],
        "surveillance": ["NFS (neutropénie)", "créatinine"]
    },
    "ceftriaxone": {
        "classe": "Céphalosporine 3G",
        "indications": ["méningite bactérienne", "pneumonie", "sepsis", "infections urinaires hautes"],
        "dosage_adulte": {
            "standard": "1–2 g IV/24h",
            "méningite": "4 g/24h (2 g × 2)"
        },
        "avantage": "1 injection/jour",
        "surveillance": ["NFS", "transaminases"]
    },
    "imipenem": {
        "classe": "Carbapénème (antibiotique de dernier recours)",
        "indications": ["infections sévères à germes multirésistants", "sepsis nosocomial", "BGN résistants"],
        "dosage_adulte": "500 mg–1 g IV toutes les 6–8h",
        "spectre": "Très large spectre (sauf SARM, Stenotrophomonas)",
        "effets_secondaires": ["convulsions (surtout si IR)", "nausées", "C. difficile"],
        "resistance": "Réserver aux situations critiques — risque résistance"
    },
    "vancomycine": {
        "classe": "Glycopeptide (anti-SARM)",
        "indications": ["infections à SARM", "méningite à pneumocoque résistant", "endocardite sur prothèse"],
        "dosage_adulte": {
            "standard": "25–30 mg/kg/jour en 2 perfusions (sur 60 min min)",
            "méningite": "60 mg/kg/jour en continu ou 15 mg/kg/6h"
        },
        "surveillance": ["résiduelle 15–20 mg/L (ou AUC 400–600 mg.h/L)", "créatinine", "NFS"],
        "toxicite": "Néphrotoxicité, ototoxicité"
    },
    "metronidazole": {
        "classe": "Nitroimidazolé",
        "indications": ["infections anaérobies", "C. difficile", "Helicobacter pylori", "trichomonase", "giardiase"],
        "dosage_adulte": {
            "IV": "500 mg toutes les 8h",
            "PO": "500 mg 3×/jour"
        },
        "effets_secondaires": ["nausées", "goût métallique", "neuropathie (traitement prolongé)", "effet antabuse (alcool)"]
    },
    "fluconazole": {
        "classe": "Antifongique azolé",
        "indications": ["candidose systémique", "méningite à Cryptocoque (VIH)", "prophylaxie candidose"],
        "dosage_adulte": {
            "candidose": "800 mg dose de charge puis 400 mg/j IV",
            "prophylaxie": "200–400 mg/j PO"
        },
        "effets_secondaires": ["hépatotoxicité", "allongement QT", "interactions médicamenteuses (CYP3A4)"]
    },

    # ─── ANTICOAGULANTS ────────────────────────────────────────
    "heparine_non_fractionnee": {
        "classe": "Anticoagulant pléiotrope",
        "indications": ["TVP/EP (traitement)", "FA (prévention thrombo-embolique)", "CIVD", "CEC", "SCA"],
        "dosage_adulte": {
            "curatif": "Bolus 80 UI/kg puis 18 UI/kg/h IVSE",
            "préventif": "5000 UI SC 2-3×/jour"
        },
        "surveillance": ["TCA cible 60–100 s (2–3× témoin)", "plaquettes (surveillance HITS)"],
        "antidote": "Sulfate de protamine 1 mg/100 UI héparine (max 50 mg en 10 min)",
        "HITS": "Thrombopénie induite par héparine — arrêt immédiat si plaquettes < 50% valeur initiale"
    },
    "enoxaparine": {
        "classe": "HBPM (héparine bas poids moléculaire)",
        "indications": ["TVP prophylaxie", "SCA", "FA", "EP traitement"],
        "dosage_adulte": {
            "prophylaxie": "0.4 mL (4000 UI) SC/24h",
            "curatif": "1 mg/kg SC toutes les 12h"
        },
        "surveillance": ["anti-Xa si IR ou obésité (cible 0.5–1 IU/mL)", "NFS"],
        "antidote": "Protamine (efficacité partielle 60%)",
        "CI_relative": "IR sévère (DFG < 30) → HNF préférable"
    },

    # ─── MÉDICAMENTS CARDIAQUES ────────────────────────────────
    "amiodarone": {
        "classe": "Antiarythmique classe III",
        "indications": ["FV réfractaire (ACR)", "TSV", "FA", "TV"],
        "dosage_adulte": {
            "ACR": "300 mg IV bolus (1ère dose) puis 150 mg",
            "FA_cardioversion": "5 mg/kg sur 1h puis 15 mg/kg/24h",
            "entretien_PO": "200 mg/jour"
        },
        "effets_secondaires": ["thyroïde (hypo/hyperthyroïdie)", "hépatotoxicité", "pneumopathie interstitielle", "dépôts cornéens", "photosensibilisation", "allongement QT"],
        "surveillance": ["ECG (QTc)", "TSH/T4 (tous les 6 mois)", "bilan hépatique", "rx thorax annuel"],
        "demi_vie": "40–55 jours (accumulation)"
    },
    "adenosine": {
        "classe": "Antiarythmique (bloc AV transitoire)",
        "indications": ["TSV para-systolique (réduction)", "diagnostic TSV vs TV"],
        "dosage": "6 mg IV rapide (bolus veineux central ou périphérique proximal), puis 12 mg si échec",
        "duree_action": "10–30 secondes",
        "effets": ["flush", "dyspnée", "BAV transitoire"],
        "contre_indications": ["asthme sévère", "BAV 2–3 degré", "WPW avec FA"]
    },
    "atropine": {
        "classe": "Parasympatholytique",
        "indications": ["bradycardie symptomatique", "BAV", "intoxication organophosphorés", "induction ISR (enfant)"],
        "dosage_adulte": {
            "bradycardie": "0.5–1 mg IV (renouvelable, max 3 mg)",
            "organophosphorés": "2–4 mg IV toutes les 5–10 min jusqu'à atropinisation"
        },
        "effets_secondaires": ["tachycardie", "mydriase", "sécheresse buccale", "rétention urinaire", "agitation (surdosage)"]
    },
    "furosemide": {
        "classe": "Diurétique de l'anse",
        "indications": ["OAP", "insuffisance cardiaque", "surcharge hydrosodée", "hyperkaliémie"],
        "dosage_adulte": {
            "IV": "20–80 mg IV (bolus ou IVSE 0.5–1 mg/kg/h)",
            "PO": "20–80 mg/jour"
        },
        "effets_secondaires": ["hypokaliémie", "hyponatrémie", "hypovolémie", "ototoxicité (hautes doses IV)"],
        "surveillance": ["ionogramme", "créatinine", "diurèse horaire"]
    },
    "digoxine": {
        "classe": "Digitalique cardiotonique",
        "indications": ["IC systolique avec FA", "contrôle fréquence cardiaque FA"],
        "dosage": "Digitalisation : 0.5–0.75 mg IV puis 0.25 mg/6h (max 1.5 mg/24h)\nEntretien : 0.0625–0.25 mg/jour",
        "toxicite": "Digoxin toxicity : nausées, troubles visuels (halos verts), arythmies, BAV\nSeuil toxique : > 2 ng/mL",
        "antidote": "Anticorps anti-digoxine (Digidot) si intoxication sévère"
    },

    # ─── CORTICOÏDES ───────────────────────────────────────────
    "hydrocortisone": {
        "classe": "Corticoïde (glucocorticoïde + minéralocorticoïde)",
        "indications": ["insuffisance surrénalienne aiguë", "choc septique réfractaire (> 0.25 µg/kg/min NA)", "SDRA précoce"],
        "dosage_adulte": {
            "insuffisance_surrenalienne": "100 mg IV bolus puis 200 mg/24h IVSE",
            "choc_septique": "200 mg/24h IVSE × 7 jours (CORTICUS)"
        },
        "effets_secondaires": ["hyperglycémie", "hypokaliémie", "immunosuppression", "myopathie"],
        "surveillance": ["glycémie /4h", "kaliémie"]
    },
    "methylprednisolone": {
        "classe": "Corticoïde puissant",
        "indications": ["SDRA (modéré-sévère précoce)", "choc anaphylactique", "exacerbation asthme/BPCO", "méningite bactérienne"],
        "dosage_adulte": {
            "SDRA": "1 mg/kg/j × 14 jours puis dégression",
            "anaphylaxie": "125 mg IV",
            "asthme": "1–2 mg/kg/j × 3–5 jours"
        },
        "surveillance": ["glycémie", "TA", "ionogramme", "infection"]
    },

    # ─── BRONCHODILATATEURS ────────────────────────────────────
    "salbutamol": {
        "classe": "β2 agoniste bronchodilatateur",
        "indications": ["bronchospasme", "asthme aigu grave", "BPCO exacerbée", "hyperkaliémie aiguë"],
        "dosage_adulte": {
            "inhalation": "2.5–5 mg nébulisation toutes les 20 min (asthme aigu)",
            "IV": "3–20 µg/min IVSE (asthme réfractaire)",
            "hyperkaliemie": "10–20 mg nébulisation (décale K+ de 0.5–1 mEq/L)"
        },
        "effets_secondaires": ["tachycardie", "tremblements", "hypokaliémie", "hyperglycémie"]
    },
    "ipratropium": {
        "classe": "Anticholinergique bronchodilatateur",
        "indications": ["bronchospasme (association salbutamol)", "BPCO exacerbée"],
        "dosage": "0.5 mg nébulisation toutes les 20 min (3 doses) puis toutes les 4–6h",
        "synergie": "Association salbutamol + ipratropium > monothérapie"
    },

    # ─── ANTICONVULSIVANTS ─────────────────────────────────────
    "diazepam": {
        "classe": "Benzodiazépine anticonvulsivante",
        "indications": ["état de mal épileptique (1ère ligne)", "sevrage alcoolique", "contractures (tétanos)"],
        "dosage_adulte": {
            "etat_de_mal": "10 mg IV lent (2 mg/min), renouvelable après 10 min",
            "sevrage_alcool": "10–20 mg PO/IV selon protocole CIWA"
        },
        "antidote": "Flumazénil 0.2–1 mg IV"
    },
    "phenytoine": {
        "classe": "Antiépileptique hydantoïne",
        "indications": ["état de mal épileptique réfractaire aux BZD", "prévention convulsions post-TCC"],
        "dosage": "Dose de charge : 18–20 mg/kg IV (max 50 mg/min) puis 5 mg/kg/j",
        "effets_secondaires": ["arythmies", "hypotension (injection rapide)", "syndrome de Stevens-Johnson"],
        "surveillance": ["ECG continu", "TA", "dosage phénytoïne (10–20 mg/L)"]
    },
    "levetiracetam": {
        "classe": "Antiépileptique (mécanisme SV2A)",
        "indications": ["état de mal épileptique (alternative)", "épilepsie"],
        "dosage": "1000–3000 mg/j (dose de charge 30 mg/kg IV sur 15 min)",
        "avantages": ["peu d'interactions", "peu d'effets cardiovasculaires"],
        "effets_secondaires": ["agitation", "troubles du comportement"]
    },

    # ─── ANTIDOTES ─────────────────────────────────────────────
    "naloxone": {
        "classe": "Antagoniste opioïde",
        "indications": ["surdosage opioïdes", "dépression respiratoire aux opioïdes"],
        "dosage": "0.4–2 mg IV (renouvelable toutes les 2–3 min, max 10 mg)\nPerfusion si longue durée action : 2/3 dose efficace/h",
        "duree_action": "30–90 min (< morphine → risque réapparition dépression respiratoire)",
        "surveillance": ["FR", "SpO2", "sédation", "douleur (ne pas précipiter sevrage)"]
    },
    "flumazenil": {
        "classe": "Antagoniste benzodiazépines",
        "indications": ["surdosage BZD", "réveil sédation"],
        "dosage": "0.2 mg IV toutes les 60 s, max 1 mg",
        "duree_action": "45–90 min (< BZD → risque re-sédation)",
        "contre_indications": ["épilepsie sous BZD (risque convulsions)", "dépendance aux BZD"]
    },
    "n_acetylcysteine": {
        "classe": "Antidote (paracétamol)",
        "indications": ["intoxication paracétamol", "hépatotoxicité"],
        "dosage": "150 mg/kg sur 1h, puis 50 mg/kg sur 4h, puis 100 mg/kg sur 16h",
        "efficacite": "Maximale si < 8h post-ingestion, mais utile jusqu'à 24h",
        "surveillance": ["transaminases", "TP", "INR", "paracétamolémie"]
    },
    "charbon_active": {
        "classe": "Adsorbant gastro-intestinal",
        "indications": ["intoxication orale récente (< 1–2h)", "certaines substances (carbamates, paracétamol)"],
        "dosage": "50 g PO ou SNG (adulte)",
        "contre_indications": ["coma sans intubation", "caustiques", "hydrocarbures", "métaux lourds"],
        "technique": "Si patient non intubé → protéger les voies aériennes"
    },

    # ─── ÉLECTROLYTES & CORRECTIONS ────────────────────────────
    "chlorure_potassium": {
        "classe": "Électrolyte",
        "indications": ["hypokaliémie (< 3.5 mmol/L)"],
        "dosage_adulte": {
            "IV_peripherique": "Max 0.5 mmol/kg/h, concentration max 40 mmol/L",
            "IV_central": "Max 20 mmol/h (concentration max 200 mmol/L)"
        },
        "vitesse_max": "10–20 mmol/h (ECG continu si > 10 mmol/h)",
        "objectif": "K+ ≥ 4.0 en REA (surtout si arythmies)",
        "jamais": "Jamais en bolus pur → arrêt cardiaque !"
    },
    "bicarbonate_sodium": {
        "classe": "Tampon alcalinisant",
        "indications": ["acidose métabolique sévère pH < 7.1", "hyperkaliémie (effet modeste)", "intoxication tricycliques/aspirine"],
        "dosage": "1–2 mmol/kg IV sur 30 min (adapter selon GAZ)",
        "effets_secondaires": ["alcalose rebond", "hypokaliémie", "hypernatrémie", "hypocalcémie ionisée"],
        "limites": "Peu efficace si acidose lactique/respiratoire — traiter la cause"
    },
    "gluconate_calcium": {
        "classe": "Électrolyte",
        "indications": ["hypocalcémie", "hyperkaliémie (cardioprotection)", "intoxication inhibiteurs calciques"],
        "dosage": "10 mL de 10% IV sur 10 min (hyperkaliémie urgence : 1 g IV direct)",
        "surveillance": ["ECG", "calcémie ionisée"]
    },
    "solumedrol": {
        "classe": "voir methylprednisolone", "ref": "methylprednisolone"
    },
    "insuline_rapide": {
        "classe": "Hypoglycémiant",
        "indications": ["hyperglycémie REA (objectif 7.8–10 mmol/L)", "hyperkaliémie aiguë", "acidocétose diabétique"],
        "dosage_adulte": {
            "IVSE_REA": "Protocole glissant selon glycémie",
            "hyperkaliemie": "10 UI + G30% 30 mL IV",
            "acidocetose": "0.1 UI/kg/h IVSE"
        },
        "objectif_REA": "Glycémie 7.8–10 mmol/L (éviter hypoglycémie < 4.4)",
        "surveillance": ["glycémie /h en IVSE", "K+"]
    },

    # ─── SOLUTÉS DE REMPLISSAGE ────────────────────────────────
    "serum_physiologique": {
        "classe": "Cristalloïde isotonique (NaCl 0.9%)",
        "indications": ["remplissage vasculaire", "dilution médicaments", "correction hyponatrémie hypertonique"],
        "composition": "Na+ 154, Cl- 154 mmol/L",
        "risques": "Acidose hyperchlorémique si grandes quantités (> 2L)",
        "utilisation_REA": "Limiter à 1–2L pour remplissage initial → préférer Ringer Lactate"
    },
    "ringer_lactate": {
        "classe": "Cristalloïde équilibré",
        "composition": "Na+ 130, K+ 4, Ca++ 1.5, Cl- 109, Lactate 28 mmol/L",
        "avantages": "Plus proche du plasma, moins d'acidose hyperchlorémique",
        "indications": ["remplissage septique", "brûlures", "chirurgie"],
        "contre_indications_relatives": ["insuffisance hépatique (métabolisme lactate)", "hyperkaliémie"]
    },
    "albumine": {
        "classe": "Colloïde naturel",
        "indications": ["hypoalbuminémie sévère < 20 g/L", "cirrhose + infection (PBB)", "remplissage choc septique réfractaire"],
        "dosage": "Albumine 20% : 50–100 mL IV (100 mL = 20 g albumine)",
        "note": "Pas recommandé en 1ère intention pour remplissage (SAFE trial)"
    },

    # ─── AUTRES MÉDICAMENTS REA ────────────────────────────────
    "omeprazole": {
        "classe": "IPP (inhibiteur pompe à protons)",
        "indications": ["prévention ulcère stress REA (VV/intubation)", "traitement RGO", "ulcère gastrique"],
        "dosage": "40 mg IV/PO × 1/jour (double dose si traitement ulcère)",
        "note": "Indiqué systématiquement en REA si ventilation mécanique > 48h ou trouble coagulation"
    },
    "heparine_preventive": {
        "classe": "HBPM prophylaxie",
        "indications": ["prévention TVP REA (tout patient alité)"],
        "dosage": "Enoxaparine 0.4 mL SC/24h (ou HNF 5000 UI SC × 2–3/j si IR)",
        "debut": "Dès admission si pas contre-indication hémorragique"
    },
    "paracetamol": {
        "classe": "Analgésique antipyrétique",
        "indications": ["fièvre", "douleur légère à modérée", "complément opioïdes (épargne morphinique)"],
        "dosage_adulte": {
            "IV": "1 g sur 15 min toutes les 6h (max 4 g/jour)",
            "PO": "500 mg–1 g toutes les 4–6h"
        },
        "max": "4 g/j (3 g si hépatopathie, vieillard, dénutri)",
        "toxicite": "Hépatotoxicité à partir de 7.5–10 g en dose unique → antidote NAC"
    },
    "metoclopramide": {
        "classe": "Antiémétique prokinétique",
        "indications": ["nausées/vomissements", "gastroparésie (nutrition entérale REA)", "reflux gastrique"],
        "dosage": "10 mg IV/PO 3×/jour (max 30 mg/jour)",
        "effets_secondaires": ["syndrome extrapyramidal", "somnolence", "allongement QT (hautes doses)"]
    },
    "lorazepam": {
        "classe": "Benzodiazépine sédatif-anxiolytique",
        "indications": ["anxiété aiguë", "état de mal épileptique", "agitation"],
        "dosage": "1–4 mg IV lent toutes les 2–6h",
        "avantage": "Pas de métabolites actifs (intérêt IR/IH)"
    },
}

# ══════════════════════════════════════════════════════════════
#  PROTOCOLES REA
# ══════════════════════════════════════════════════════════════
PROTOCOLES = {
    "sepsis_choc_septique": {
        "titre": "SEPSIS & CHOC SEPTIQUE (Surviving Sepsis Campaign 2021)",
        "definition": {
            "sepsis": "Dysfonction d'organe menaçant le pronostic vital secondaire à une infection (SOFA ≥ 2)",
            "choc_septique": "Sepsis + vasopresseurs pour PAM ≥ 65 mmHg + lactates > 2 mmol/L malgré remplissage"
        },
        "bundle_1h": [
            "1. Mesurer les lactates (répéter si > 2 mmol/L)",
            "2. Hémocultures AVANT antibiotiques (2 paires min)",
            "3. Antibiotiques large spectre dans l'HEURE",
            "4. Cristalloïdes 30 mL/kg si hypotension ou lactates > 4 mmol/L",
            "5. Vasopresseurs si PAM < 65 mmHg malgré remplissage → Noradrénaline"
        ],
        "antibiotherapie": {
            "sans_foyer": "Piperacilline-Tazobactam 4.5g/6h + Amikacine 25-30 mg/kg/24h",
            "pneumonie": "C3G + Macrolide (ou Levofloxacine si allergie)",
            "urinaire": "C3G ± aminoside selon BMR",
            "abdominale": "Pip-Tazo + Metronidazole",
            "meningite": "Ceftriaxone 4g/24h + Dexamethasone 10mg/6h × 4 jours",
            "duree": "7–10 jours (réévaluation J3 selon évolution)"
        },
        "objectifs": {
            "PAM": "> 65 mmHg (75–85 si ATCD HTA ou coronarien)",
            "diurese": "> 0.5 mL/kg/h",
            "lactates": "Clairance > 10%/2h (cible < 2 mmol/L)",
            "ScvO2": "> 70%",
            "glycemie": "< 10 mmol/L"
        },
        "corticoides": "Hydrocortisone 200 mg/24h IVSE si choc réfractaire (NA > 0.25 µg/kg/min)",
        "controle_source": "Chirurgie/drainage urgent si foyer accessible (délai max 6–12h)"
    },

    "arret_cardiaque_rcp": {
        "titre": "ARRÊT CARDIAQUE — RCP (ERC 2021)",
        "chaine_survie": [
            "1. Reconnaissance précoce + appel secours",
            "2. RCP précoce (30:2 ou 100-120/min sans ventilation initiale)",
            "3. Défibrillation précoce (FV/TV sans pouls)",
            "4. Soins avancés (réanimation médicalisée)",
            "5. Soins post-réanimation"
        ],
        "algorithme_FV_TV": {
            "1": "Choc électrique externe 200 J (biphasique) → RCP 2 min",
            "2": "Vérifier rythme → si FV/TV : 2ème CEE → RCP 2 min",
            "3": "ADRENALINE 1 mg IV → RCP 2 min → CEE si FV/TV",
            "4": "AMIODARONE 300 mg IV si FV/TV persistante après 3 CEE",
            "5": "Adrenaline 1 mg toutes les 3–5 min (cycles alternés)"
        },
        "algorithme_asystolie_AESP": {
            "1": "RCP 2 min + Adrenaline 1 mg IV dès accès veineux",
            "2": "Chercher causes réversibles (4H 4T)",
            "3": "Adrenaline toutes les 3–5 min"
        },
        "4H_4T": {
            "4H": ["Hypoxie", "Hypovolémie", "Hypo/Hyperkaliémie", "Hypothermie"],
            "4T": ["Thrombose coronaire/pulmonaire", "Tamponnade", "Tension pneumothorax", "Toxiques"]
        },
        "soins_post_reanimation": [
            "Coronarographie urgente si sus-décalage ST",
            "Hypothermie thérapeutique 32–36°C × 24h (si coma post-ACR)",
            "Éviter hyperthermie, hypoglycémie, hypotension",
            "EEG précoce (48–72h) si coma persistant"
        ]
    },

    "ventilation_mecanique": {
        "titre": "VENTILATION MÉCANIQUE PROTECTRICE",
        "parametres_initiaux": {
            "Vt": "6 mL/kg de poids idéal prédit (PIP)",
            "FR": "12–20/min",
            "PEEP": "≥ 5 cmH2O (titrer selon FiO2 nécessaire)",
            "FiO2": "100% initiale puis titrer pour SpO2 92–96%",
            "rapport_I:E": "1:2 (prolonger expiration si bronchospasme)",
            "mode": "VAC (Volume Assisté Contrôlé) initialement"
        },
        "objectifs": {
            "SpO2": "92–96% (88–92% si BPCO)",
            "PaO2": "60–80 mmHg",
            "PaCO2": "35–45 mmHg (tolerer jusqu'à 60 mmHg si hypercapnie permissive SDRA)",
            "pH": "7.25–7.45",
            "Pression_plateau": "< 30 cmH2O",
            "Pression_motrice": "< 15 cmH2O (Pp - PEEP)"
        },
        "sdra": {
            "definition": "Berlin 2012 : début < 7j, opacités bilatérales, OAP non cardiogénique, PaO2/FiO2 < 300",
            "leger": "PaO2/FiO2 200–300 + PEEP ≥ 5",
            "moderé": "PaO2/FiO2 100–200 + PEEP ≥ 5",
            "sévère": "PaO2/FiO2 < 100 + PEEP ≥ 5",
            "traitement": [
                "Vt 4–6 mL/kg PIP (hypercapnie permissive acceptée)",
                "PEEP haute (PEEP/FiO2 table ARMA)",
                "Décubitus ventral > 16h/j si PaO2/FiO2 < 150",
                "Curarisation 48h si PaO2/FiO2 < 150 (Cisatracurium)",
                "Corticoïdes discutés (Méthylprednisolone 1 mg/kg/j précoce)"
            ]
        },
        "sevrage_ventilation": {
            "criteres_ERS": [
                "Cause réversible améliorée",
                "FiO2 ≤ 0.4 pour SpO2 ≥ 90%",
                "PEEP ≤ 8 cmH2O",
                "Hémodynamique stable sans vasopresseurs (ou faibles doses)",
                "Vigil et coopérant (RASS 0 à -2)",
                "Toux efficace"
            ],
            "epreuve_VS": "Ventilation spontanée sur pièce en T ou AI 7–8 cmH2O × 30–120 min",
            "criteres_echec": ["FR > 35/min", "SpO2 < 90%", "FC > 140/min ou variation > 20%", "PA > 180 ou < 90 mmHg", "agitation", "sueurs"]
        }
    },

    "etat_de_choc": {
        "titre": "ÉTATS DE CHOC — Classification et traitement",
        "classification": {
            "hypovolemique": {
                "causes": ["hémorragie", "déshydratation", "3ème secteur (brûlures, pancréatite)"],
                "traitement": ["Remplissage cristalloïdes", "Transfusion si Hb < 7 g/dL ou si hémorragie active", "Contrôle hémorragie en urgence"]
            },
            "cardiogénique": {
                "causes": ["IDM étendu", "myocardite", "tamponnade", "valve"],
                "hemodynamique": "IC < 2.2 L/min/m², PAPO > 18 mmHg",
                "traitement": ["Dobutamine 5–20 µg/kg/min", "Noradrénaline si hypotension profonde", "Revascularisation coronaire urgente si IDM", "ECMO si réfractaire"]
            },
            "distributif": {
                "causes": ["sepsis (le plus fréquent)", "anaphylaxie", "choc spinal"],
                "traitement_anaphylaxie": [
                    "Adrénaline 0.3–0.5 mg IM (cuisse) IMMÉDIATEMENT",
                    "Position allongée jambes surélevées",
                    "O2 haut débit",
                    "Remplissage NaCl 0.9%",
                    "Antihistaminique H1+H2 + corticoïdes (traitement 2ème ligne)"
                ]
            },
            "obstructif": {
                "causes": ["EP massive", "tamponnade", "pneumothorax compressif"],
                "EP_massive": ["Thrombolyse (Alteplase 100 mg sur 2h) si choc", "Héparine dès diagnostic", "Embolectomie chirurgicale si thrombolyse CI"],
                "tamponnade": "Péricardiocentèse urgente",
                "pneumothorax_compressif": "Exsufflation aiguille 2ème EIC ligne médio-claviculaire IMMÉDIATEMENT"
            }
        }
    },

    "score_sofa": {
        "titre": "SCORE SOFA (Sequential Organ Failure Assessment)",
        "systemes": {
            "respiratoire": {
                "0": "PaO2/FiO2 ≥ 400",
                "1": "PaO2/FiO2 300–400",
                "2": "PaO2/FiO2 200–300",
                "3": "PaO2/FiO2 100–200 + VM",
                "4": "PaO2/FiO2 < 100 + VM"
            },
            "coagulation": {
                "0": "Plaquettes ≥ 150 G/L",
                "1": "100–150 G/L",
                "2": "50–100 G/L",
                "3": "20–50 G/L",
                "4": "< 20 G/L"
            },
            "foie": {
                "0": "Bilirubine < 20 µmol/L",
                "1": "20–32",
                "2": "33–101",
                "3": "102–204",
                "4": "> 204 µmol/L"
            },
            "cardiovasculaire": {
                "0": "PAM ≥ 70 mmHg",
                "1": "PAM < 70 mmHg",
                "2": "Dopamine ≤ 5 ou Dobutamine",
                "3": "Dopamine > 5 ou NA/A ≤ 0.1 µg/kg/min",
                "4": "Dopamine > 15 ou NA/A > 0.1 µg/kg/min"
            },
            "neurologique": {
                "0": "Glasgow 15",
                "1": "Glasgow 13–14",
                "2": "Glasgow 10–12",
                "3": "Glasgow 6–9",
                "4": "Glasgow < 6"
            },
            "renal": {
                "0": "Créatinine < 110 µmol/L",
                "1": "110–170",
                "2": "171–299",
                "3": "300–440 ou diurèse < 500 mL/j",
                "4": "> 440 µmol/L ou diurèse < 200 mL/j"
            }
        },
        "interpretation": "Score max 24. SOFA ≥ 2 = dysfonction d'organe. Mortalité : SOFA < 6 = < 10%, SOFA 10–12 = 40–50%, SOFA > 15 = > 90%"
    },

    "score_glasgow": {
        "titre": "SCORE DE GLASGOW (GCS)",
        "ouverture_yeux": {
            "4": "Spontanée",
            "3": "À la voix",
            "2": "À la douleur",
            "1": "Aucune"
        },
        "reponse_verbale": {
            "5": "Orientée",
            "4": "Confuse",
            "3": "Mots inappropriés",
            "2": "Sons incompréhensibles",
            "1": "Aucune"
        },
        "reponse_motrice": {
            "6": "Obéit aux ordres",
            "5": "Localise la douleur",
            "4": "Retrait flexion",
            "3": "Flexion anormale (décortication)",
            "2": "Extension (décérébration)",
            "1": "Aucune"
        },
        "interpretation": "Min 3, Max 15. GCS ≤ 8 = coma → intubation. GCS ≤ 13 = altération conscience significative.",
        "total_min": 3,
        "total_max": 15
    },

    "score_rass": {
        "titre": "SCORE RASS (Richmond Agitation-Sedation Scale)",
        "scores": {
            "+4": "Combatif — violent, danger immédiat",
            "+3": "Très agité — arrache cathéters, agressif",
            "+2": "Agité — mouvements non intentionnels fréquents",
            "+1": "Anxieux — anxieux mais sans agression",
            "0": "Éveillé et calme",
            "-1": "Somnolent — yeux ouverts > 10 sec",
            "-2": "Légèrement sédaté — yeux ouverts < 10 sec",
            "-3": "Modérément sédaté — mouvement à la voix, pas de contact",
            "-4": "Sédation profonde — réponse à la stimulation physique",
            "-5": "Non éveillable — aucune réponse"
        },
        "cibles_REA": {
            "standard": "RASS -2 à -3 (sédation modérée)",
            "sevrage_VM": "RASS 0 à -1",
            "SDRA_sévère": "RASS -3 à -4 (curarisation)"
        }
    },

    "sedation_analgesia_REA": {
        "titre": "SÉDATION-ANALGÉSIE EN RÉANIMATION (ABCDEF Bundle)",
        "ABCDEF": {
            "A": "Assess, prevent, manage PAIN (Évaluer et traiter la douleur — CPOT, EVA)",
            "B": "Both SAT (Spontaneous Awakening Trials) and SBT (Spontaneous Breathing Trials)",
            "C": "Choice of Analgesia and Sedation (Analgesia-first, RASS cible léger)",
            "D": "Delirium Assess, prevent, manage (Évaluer avec CAM-ICU)",
            "E": "Early mobility and Exercise (Mobilisation précoce)",
            "F": "Family Engagement (Impliquer la famille)"
        },
        "principes": [
            "ANALGESIA FIRST : traiter la douleur avant la sédation",
            "Sédation légère préférée (RASS 0 à -2) sauf indication spécifique (SDRA, HTIC)",
            "Évaluation horaire RASS + CPOT",
            "CAM-ICU quotidien pour dépistage delirium",
            "Éviter les benzodiazépines (risque delirium) — préférer propofol/dexmedetomidine"
        ],
        "echelles_douleur": {
            "conscient": "EVA (Échelle Visuelle Analogique 0–10) ou EN",
            "inconscient": "CPOT (Critical Care Pain Observation Tool) ou BPS"
        },
        "delirium_CAM_ICU": {
            "criteres": [
                "1. Début aigu ou fluctuant de l'état mental",
                "2. Inattention (score < 8/10 aux lettres ASE)",
                "3. Conscience altérée (RASS ≠ 0) OU désorganisation pensée",
                "Délirium = critères 1 + 2 + 3 ou 4"
            ],
            "traitement": ["Éliminer cause organique (infection, médicaments)", "Halopéridol 2.5–5 mg IV/PO si agitation (pas en prophylaxie)", "Dexmedetomidine si sevrage VM difficile", "Réorientation, lumière naturelle, sommeil"]
        }
    },

    "nutrition_REA": {
        "titre": "NUTRITION EN RÉANIMATION",
        "principes": [
            "Début entérale précoce (24–48h) si intestin fonctionnel",
            "Objectif calorique : 25–30 kcal/kg/j",
            "Objectif protéique : 1.2–2 g/kg/j",
            "Parentérale si entérale impossible > 3–5 jours"
        ],
        "voie_enterale": {
            "debut": "Débit 10–20 mL/h → augmentation progressive",
            "position": "30–45° (prévention pneumonie d'inhalation)",
            "residus": "Tolérer jusqu'à 200–500 mL avant de stopper",
            "prokinetique": "Metoclopramide 10 mg IV × 3/j si résidus élevés"
        },
        "surveillance": ["glycémie /4h", "triglycérides (si propofol)", "phosphore (syndrome de renutrition)", "bilan azoté"],
        "syndrome_renutrition": "Hypophosphatémie sévère à J2–J4 de la reprise nutritive → démarrer lentement chez dénutri sévère"
    },

    "prevention_infections": {
        "titre": "PRÉVENTION DES INFECTIONS EN REA",
        "pneumonie_vm": {
            "titre": "Prévention PAVM (Pneumonie Acquise sous Ventilation Mécanique)",
            "mesures": [
                "Position demi-assise 30–45°",
                "Hygiène bucco-dentaire (brossage × 3/j + chlorhexidine)",
                "Aspiration sous-glottique continue",
                "Pression ballonnet sonde : 25–30 cmH2O",
                "Circuit ventilateur : changer si visible souillé (pas de routine)",
                "Sevrage ventilateur quotidien (évaluation critères extubation)"
            ]
        },
        "infection_catheter": {
            "titre": "Prévention des ILC (Infections Liées aux Cathéters)",
            "mesures": [
                "Préparation cutanée : chlorhexidine alcoolique 2%",
                "Technique aseptique stricte (chapeau, masque, blouse, gants stériles)",
                "Site préférentiel : sous-clavière > jugulaire > fémorale",
                "Évaluation quotidienne nécessité du cathéter",
                "Pansement transparent ou gaze stérile (changer /7j ou si souillé)",
                "Pas de changement systématique (sur guide ou nouveau site)"
            ]
        }
    },

    "insuffisance_renale_aigue": {
        "titre": "INSUFFISANCE RÉNALE AIGUË (IRA) EN RÉANIMATION",
        "definition_KDIGO": {
            "stade1": "Créatinine × 1.5–1.9 ou ↑ ≥ 26.5 µmol/L en 48h, ou diurèse < 0.5 mL/kg/h × 6–12h",
            "stade2": "Créatinine × 2–2.9 ou diurèse < 0.5 mL/kg/h × 12h",
            "stade3": "Créatinine × 3 ou > 353 µmol/L ou EER, ou diurèse < 0.3 mL/kg/h × 24h ou anurie × 12h"
        },
        "causes_prerenal": ["hypovolémie", "choc", "sténose artère rénale"],
        "causes_rénal": ["NTA (ischémique ou néphrotoxique)", "glomérulonéphrite", "néphrite interstitielle"],
        "causes_postrenal": ["obstacle (lithiase, adénome, tumeur)"],
        "traitement": [
            "Traiter la cause",
            "Hémodynamique : PAM ≥ 65 mmHg, normovolémie",
            "Éviter néphrotoxiques (AINS, contraste iodé, aminosides)",
            "Adapter les posologies médicaments (DFG estimé)",
            "Indications EER : hyperkaliémie réfractaire, acidose sévère, surcharge hydrique, urémie symptomatique"
        ],
        "indications_EER_urgences": ["K+ > 6.5 mmol/L réfractaire", "pH < 7.15", "OAP réfractaire", "Urée > 30 mmol/L + signes urémiques"]
    }
}

# ══════════════════════════════════════════════════════════════
#  VALEURS NORMALES & INTERPRÉTATION
# ══════════════════════════════════════════════════════════════
VALEURS_NORMALES = {
    "signes_vitaux": {
        "FC":          {"normal": "60–100 bpm",     "bradycardie": "< 60",  "tachycardie": "> 100", "critique": "< 40 ou > 150"},
        "PA_systolique":{"normal": "90–140 mmHg",   "hypotension": "< 90",  "urgence": "< 70 ou > 180"},
        "PA_diastolique":{"normal": "60–90 mmHg"},
        "PAM":         {"normal": "70–105 mmHg",    "objectif_REA": "≥ 65 mmHg", "critique": "< 60"},
        "SpO2":        {"normal": "95–100%",         "préoccupant": "< 92%", "critique": "< 88%"},
        "FR":          {"normal": "12–20/min",       "bradypnée": "< 10",    "tachypnée": "> 25", "critique": "> 35"},
        "température": {"normal": "36.5–37.5°C",    "hyperthermie": "> 38.5","hypothermie": "< 35", "critique": "> 40 ou < 32"},
        "Glasgow":     {"normal": "15",              "coma": "≤ 8",          "intubation": "≤ 8"},
        "diurese":     {"normal": "0.5–1 mL/kg/h",  "oligurie": "< 0.5 mL/kg/h", "anurie": "< 100 mL/24h"}
    },
    "biologie": {
        "hemoglobine":     {"homme": "130–175 g/L",    "femme": "120–160 g/L",  "transfusion_REA": "< 70 g/L"},
        "leucocytes":      {"normal": "4–10 G/L",      "leucopénie": "< 4",     "hyperleucocytose": "> 10"},
        "plaquettes":      {"normal": "150–400 G/L",   "thrombopénie": "< 100", "critique": "< 20"},
        "creatinine":      {"normal": "60–110 µmol/L (H), 45–90 (F)", "IRA": "doubler valeur base"},
        "uree":            {"normal": "3–8 mmol/L",    "urémie": "> 20"},
        "sodium":          {"normal": "135–145 mmol/L","hyponatrémie": "< 130", "hypernatrémie": "> 150"},
        "potassium":       {"normal": "3.5–5.0 mmol/L","hypokaliémie": "< 3.0","hyperkaliémie": "> 5.5", "urgence": "> 6.5"},
        "glycemie":        {"normal": "3.9–6.1 mmol/L","objectif_REA": "7.8–10 mmol/L","hypoglycémie": "< 3.9"},
        "lactates":        {"normal": "< 2 mmol/L",    "élevé": "2–4 (perfusion diminuée)", "critique": "> 4 (choc)"},
        "CRP":             {"normal": "< 10 mg/L",     "élevé": "> 100 (infection bactérienne probable)"},
        "procalcitonine":  {"normal": "< 0.1 ng/mL",  "infection": "> 0.5",    "sepsis": "> 2"},
        "troponine":       {"normal": "< 40 ng/L (hs-TnI)", "SCA": "↑ progressif"},
        "BNP":             {"normal": "< 100 pg/mL",   "IC": "> 400"},
        "pH_arteriel":     {"normal": "7.35–7.45",     "acidose": "< 7.35",     "alcalose": "> 7.45"},
        "PaO2":            {"normal": "80–100 mmHg",   "hypoxémie": "< 60",     "objectif_REA": "60–80"},
        "PaCO2":           {"normal": "35–45 mmHg",    "hypercapnie": "> 45",   "hypocapnie": "< 35"},
        "HCO3":            {"normal": "22–26 mmol/L"},
        "rapport_PF":      {"normal": "> 400",         "SDRA_léger": "200–300","SDRA_mod": "100–200","SDRA_sévère": "< 100"},
        "INR":             {"normal": "0.9–1.2",       "anticoagulation": "2–3", "TP < 50%": "risque hémorragique"},
        "albumine":        {"normal": "35–50 g/L",     "malnutrition": "< 30"},
        "amylase_lipase":  {"normal": "< 100 UI/L",   "pancréatite": "× 3 normale"}
    }
}

# ══════════════════════════════════════════════════════════════
#  INTERACTIONS MÉDICAMENTEUSES IMPORTANTES
# ══════════════════════════════════════════════════════════════
INTERACTIONS = {
    ("morphine", "midazolam"): {
        "type": "MAJEURE",
        "effet": "Potentialisation de la dépression respiratoire et sédation excessive",
        "conduite": "Réduire les doses, surveillance respiratoire renforcée, équipement de réanimation disponible"
    },
    ("amiodarone", "digoxine"): {
        "type": "MAJEURE",
        "effet": "Augmentation de la digoxinémie × 2 → risque toxicité digitalique",
        "conduite": "Réduire dose digoxine de 50%, surveillance digoxinémie et ECG"
    },
    ("vancomycine", "aminosides"): {
        "type": "MAJEURE",
        "effet": "Néphrotoxicité et ototoxicité additives",
        "conduite": "Éviter l'association si possible, surveillance créatinine quotidienne, doser les deux"
    },
    ("noradrenaline", "imao"): {
        "type": "CONTRE-INDICATION",
        "effet": "Crise hypertensive grave",
        "conduite": "Contre-indiqué absolument"
    },
    ("ketamine", "halogenés"): {
        "type": "MAJEURE",
        "effet": "Arythmies ventriculaires",
        "conduite": "Association déconseillée en anesthésie"
    },
    ("heparine", "aas"): {
        "type": "MODÉRÉE",
        "effet": "Risque hémorragique augmenté",
        "conduite": "Association possible mais surveillance accrue, contre-indiquer AAS à fortes doses"
    },
    ("propofol", "fentanyl"): {
        "type": "MODÉRÉE",
        "effet": "Potentialisation sédation et hypotension",
        "conduite": "Réduire les doses, titration prudente, surveillance hémodynamique"
    },
    ("furosemide", "aminosides"): {
        "type": "MAJEURE",
        "effet": "Ototoxicité et néphrotoxicité additives",
        "conduite": "Éviter si possible, espacer les injections, surveiller la fonction rénale"
    }
}

# ══════════════════════════════════════════════════════════════
#  URGENCES MÉDICALES — Réponses rapides
# ══════════════════════════════════════════════════════════════
URGENCES = {
    "hyperkaliemie_severe": {
        "titre": "Hyperkaliémie sévère (K+ ≥ 6.5 mmol/L)",
        "urgence": "EXTRÊME — risque d'arrêt cardiaque",
        "traitement_immediat": [
            "1. ECG IMMÉDIAT (ondes T pointues, QRS élargi, FA, FV)",
            "2. Gluconate de calcium 1 g IV en 5 min (cardioprotection)",
            "3. Insuline rapide 10 UI + G30% 100 mL IV",
            "4. Salbutamol 10–20 mg nébulisation",
            "5. Bicarbonate Na 50–100 mEq si acidose (pH < 7.2)",
            "6. Kayexalate (résine échangeuse) PO/rectale (effet lent)",
            "7. EER urgente si réfractaire ou oligo-anurie"
        ]
    },
    "hypoglycemie_severe": {
        "titre": "Hypoglycémie sévère (< 2.5 mmol/L)",
        "traitement": [
            "1. Arrêt insuline IVSE si en cours",
            "2. G30% 30–50 mL IV direct (= 9–15 g glucose)",
            "3. Contrôle glycémie dans 15 min",
            "4. Si conscient : sucre PO puis collation",
            "5. IVSE G10% si insuline longue durée ou sulfamides",
            "6. Glucagon 1 mg IM/SC si pas d'abord veineux (non diabétique de type 2)"
        ]
    },
    "anaphylaxie": {
        "titre": "Choc anaphylactique",
        "urgence": "VITALE",
        "traitement": [
            "1. ADRÉNALINE 0.3–0.5 mg IM cuisse antérolatérale IMMÉDIATEMENT",
            "2. Appel aide + allonger patient (jambes surélevées si hypotension)",
            "3. O2 haut débit (15 L/min masque haute concentration)",
            "4. Remplissage NaCl 0.9% 1–2L rapide IV",
            "5. 2ème dose adrénaline IM si pas amélioration après 5 min",
            "6. Si intubation nécessaire → Kétamine + Suxaméthonium (bronchospasme)",
            "7. Corticoïdes (Méthylprednisolone 125 mg IV) + Anti-H1 (Phéniramine) 2ème ligne"
        ],
        "causes_frequentes": ["médicaments (pénicillines, AINS, curares)", "latex", "venins d'insectes", "aliments (arachides, fruits mer)"]
    },
    "oed_aigu_poumon": {
        "titre": "OAP (Œdème Aigu du Poumon) cardiogénique",
        "traitement": [
            "1. Position assise jambes pendantes",
            "2. O2 haut débit → VNI (CPAP PEEP 5–10 cmH2O) si SpO2 < 90%",
            "3. Furosémide 40–80 mg IV",
            "4. Dérivés nitrés (si PA ≥ 90 mmHg) : Risordan 1–2 mg/h IVSE",
            "5. Traiter la cause (FA → cardioversion, poussée HTA → loxen)",
            "6. Si PA < 80 mmHg : Dobutamine 5 µg/kg/min + Noradrénaline"
        ]
    },
    "pneumothorax_compressif": {
        "titre": "Pneumothorax compressif",
        "urgence": "VITALE — mort en minutes",
        "diagnostic": "Déviation trachée, absence murmure vésiculaire, tympanisme, hypotension, tachycardie",
        "traitement": [
            "1. NE PAS ATTENDRE RADIO — traiter cliniquement",
            "2. Exsufflation aiguille : 2ème espace intercostal, ligne médio-claviculaire, bord supérieur côte",
            "3. Aiguille 14G → sifflement d'air = confirme diagnostic",
            "4. Drain thoracique ensuite en urgence (5ème EIC ligne axillaire antérieure)"
        ]
    },
    "etat_de_mal_epileptique": {
        "titre": "État de Mal Épileptique (EME)",
        "definition": "Crise > 5 min ou 2 crises sans retour à la conscience",
        "traitement": [
            "0–5 min : Sécuriser, O2, voie veineuse, glycémie",
            "5–10 min : Diazépam 10 mg IV (ou Midazolam 5–10 mg IM/buccal si pas d'accès veineux)",
            "10–30 min : 2ème BZD si persistance (Clonazépam 1 mg IV)",
            "30 min : Phénytoine 18 mg/kg IV (max 50 mg/min) ou Lévétiracétam 30 mg/kg IV",
            "60 min : EME réfractaire → Propofol ou Midazolam ou Phénobarbital en REA"
        ],
        "bilan": ["Glycémie capillaire", "Ionogramme + Ca++ + Mg++", "NFS + CRP", "Toxiques", "EEG urgent", "Imagerie cérébrale"]
    }
}
