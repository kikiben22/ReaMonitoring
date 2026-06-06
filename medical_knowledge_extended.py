"""
EXTENSION BASE DE CONNAISSANCES MÉDICALES
Maladies, Symptômes, Examens, Signes Vitaux
Pour l'Assistant IA Médical Professionnel REA
"""

# ══════════════════════════════════════════════════════════════
#  MALADIES — Descriptions, symptômes, traitements, examens
# ══════════════════════════════════════════════════════════════

MALADIES = {

    # ─── CARDIOLOGIE ─────────────────────────────────────────
    "infarctus_myocarde": {
        "titre": "Infarctus du Myocarde (IDM / STEMI / NSTEMI)",
        "definition": "Nécrose myocardique par occlusion coronarienne aiguë",
        "symptomes": [
            "Douleur thoracique constrictive > 20 min",
            "Irradiation bras gauche, mâchoire, épigastre",
            "Dyspnée, sueurs, nausées",
            "Pâleur, angoisse de mort",
            "Parfois silencieux (diabétique, vieux)"
        ],
        "signes_vitaux": {
            "FC": "Variable — bradycardie (IDM inférieur) ou tachycardie (choc)",
            "PA": "Peut s'effondrer (choc cardiogénique)",
            "SpO2": "< 94% si OAP associé"
        },
        "examens": {
            "ECG": "Sus-décalage ST ≥ 1mm (STEMI) | Sous-décalage, onde T négative (NSTEMI)",
            "Troponine": "Élévation en 3-6h, pic à 12-24h (Tn I/T ultrasensible)",
            "Biologie": "NFS, TP, TCA, groupe sanguin, BNP",
            "Echo_coeur": "Hypokinésie, fraction éjection, épanchement",
            "Coronarographie": "Diagnostic et traitement (angioplastie)"
        },
        "traitement_immediat": [
            "Aspirine 250 mg + Ticagrélor 180 mg (ou Clopidogrel 600 mg)",
            "Héparine IV : 5000 UI bolus",
            "O2 si SpO2 < 90%",
            "Morphine 2-4 mg IV si douleur intense",
            "Coronarographie urgente < 2h (STEMI) ou < 24h (NSTEMI haut risque)"
        ],
        "contre_indications": ["Thrombolyse si >12h ou saignement actif"],
        "complications": ["Choc cardiogénique", "OAP", "Trouble du rythme", "Rupture cardiaque"]
    },

    "insuffisance_cardiaque": {
        "titre": "Insuffisance Cardiaque Aiguë (ICA) / OAP",
        "definition": "Incapacité du cœur à maintenir un débit suffisant",
        "symptomes": [
            "Dyspnée de repos, orthopnée",
            "Crépitants bilatéraux en marée montante",
            "Œdèmes des membres inférieurs",
            "Distension jugulaire",
            "Mousse rosée (OAP sévère)"
        ],
        "signes_vitaux": {
            "SpO2": "< 90% en cas d'OAP",
            "FR": "> 25/min",
            "PA": "Variable — élevée (surcharge), basse (choc cardiogénique)"
        },
        "examens": {
            "Radio_thorax": "Cardiomégalie, redistribution vasculaire, opacités alvéolaires",
            "BNP_NTproBNP": "BNP > 100 pg/mL | NT-proBNP > 300 pg/mL",
            "Echo_coeur": "FE réduite ou préservée, dilatation cavités",
            "ECG": "Arythmie, BBG, HVG",
            "Biologie": "Troponine, fonction rénale, ionogramme"
        },
        "traitement_immediat": [
            "Position demi-assise",
            "VNI (BiPAP/CPAP) si SpO2 < 90%",
            "Furosémide 40-80 mg IV",
            "Dérivés nitrés si PA ≥ 110 mmHg",
            "O2 haut débit (masque haute concentration)",
            "Intubation si Glasgow < 10 ou épuisement"
        ]
    },

    "fibrillation_atriale": {
        "titre": "Fibrillation Atriale (FA)",
        "definition": "Arythmie supraventriculaire avec activité auriculaire anarchique",
        "symptomes": ["Palpitations", "Dyspnée", "Fatigue", "Lipothymies", "Parfois asymptomatique"],
        "signes_vitaux": {
            "FC": "Irrégulière, souvent > 100 bpm (FA rapide)",
            "PA": "Variable"
        },
        "examens": {
            "ECG": "Absence d'onde P, intervalles RR irréguliers",
            "Echo_coeur": "Thrombus OG, valvulopathie, FE",
            "Biologie": "TSH (hyperthyroïdie), K+, Mg2+, INR si sous AVK"
        },
        "traitement": {
            "controle_frequence": "Bêtabloquant (métoprolol 5 mg IV) ou digoxine ou amiodarone",
            "cardioversion": "Amiodarone 300 mg IV ou choc électrique si instable",
            "anticoagulation": "Héparine IV ou HBPM — score CHA2DS2-VASc"
        }
    },

    # ─── PNEUMOLOGIE ─────────────────────────────────────────
    "pneumonie": {
        "titre": "Pneumonie Aiguë Communautaire (PAC)",
        "definition": "Infection du parenchyme pulmonaire",
        "symptomes": [
            "Fièvre > 38.5°C",
            "Toux productive (crachats purulents/rouillés)",
            "Dyspnée, douleur pleurale",
            "Matité à la percussion",
            "Diminution MV + souffle tubaire"
        ],
        "signes_vitaux": {
            "T°": "> 38.5°C",
            "FR": "> 20/min",
            "SpO2": "Variable selon sévérité",
            "FC": "Tachycardie"
        },
        "examens": {
            "Radio_thorax": "Opacité alvéolaire localisée",
            "NFS": "Hyperleucocytose (PNN élevés)",
            "CRP_PCT": "CRP > 100 mg/L, Procalcitonine > 0.5",
            "Hémocultures": "2 séries avant antibiotiques",
            "ECBC": "Examen Cytobactériologique des Crachats",
            "TDM_thorax": "Si doute, pleurésie, SDRA"
        },
        "scores": {
            "CURB65": "≥ 3 = hospitalisation USI requise",
            "PSI_PORT": "Classe IV-V = réanimation"
        },
        "traitement": {
            "leger_modere": "Amoxicilline 1g × 3/j ou Amox-Clav 1g × 3/j",
            "severe_hôpital": "C3G (Ceftriaxone 2g/j) + Macrolide ou Fluoroquinolone",
            "tres_severe_REA": "Piperacilline-Tazobactam 4g × 4/j + Amikacine + Levofloxacine"
        }
    },

    "embolie_pulmonaire": {
        "titre": "Embolie Pulmonaire (EP)",
        "definition": "Obstruction artérielle pulmonaire par thrombus",
        "symptomes": [
            "Dyspnée brutale (symptôme principal)",
            "Douleur pleurale",
            "Hémoptysie",
            "Lipothymie / syncope",
            "Tachycardie",
            "Signes TVP (mollet chaud, douloureux)"
        ],
        "signes_vitaux": {
            "SpO2": "< 95% souvent",
            "FC": "Tachycardie > 100 bpm",
            "PA": "Peut s'effondrer (EP massive)"
        },
        "examens": {
            "D-dimeres": "< 0.5 µg/mL = exclut EP si probabilité faible",
            "ECG": "Tachycardie sinusale, S1Q3T3, BBD, AC/FA",
            "Echo_coeur": "Cœur pulmonaire aigu, dilatation VD",
            "Angio_TDM": "Gold standard — visualise le thrombus",
            "Scintigraphie": "Alternative si contre-indication scanner"
        },
        "score_wells": {
            "interpretation": "Score ≥ 5 = EP probable → angio-TDM directement",
            "items": "TVP clinique (+3), FC>100 (+1.5), chirurgie récente (+1.5), TVP/EP antérieure (+1.5), hémoptysie (+1), cancer actif (+1), autre diagnostic moins probable (+3)"
        },
        "traitement": {
            "hemodinamique_stable": "Anticoagulation : HNF IV ou HBPM ou AOD (rivaroxaban)",
            "instable_massive": "Thrombolyse : Altéplase 100 mg en 2h",
            "contre_indication_lyse": "Embolectomie chirurgicale"
        }
    },

    # ─── NEUROLOGIE ──────────────────────────────────────────
    "avc_ischemique": {
        "titre": "AVC Ischémique (Accident Vasculaire Cérébral)",
        "definition": "Infarctus cérébral par occlusion artérielle",
        "symptomes": [
            "Hémiplégie / hémiparésie unilatérale",
            "Déviation de la face (paralysie faciale)",
            "Troubles de la parole (aphasie, dysarthrie)",
            "Trouble visuel (amaurose, hémianopsie)",
            "Trouble de conscience (AVC massif)",
            "Céphalées intenses (si hémorragique)"
        ],
        "score_FAST": {
            "F": "Face asymétrique",
            "A": "Arm weakness (faiblesse bras)",
            "S": "Speech trouble (parole)",
            "T": "Time to call SAMU — délai crucial"
        },
        "signes_vitaux": {
            "PA": "Souvent élevée (réaction de Cushing) — NE PAS traiter sauf > 220/120",
            "T°": "Fièvre aggrave le pronostic",
            "Glycémie": "Hypoglycémie peut mimer AVC"
        },
        "examens": {
            "TDM_cérébral": "Sans injection en urgence — exclut hémorragie",
            "IRM_DWI": "Confirme l'infarctus dans les 30 min",
            "Angio_TDM": "Localise l'occlusion pour thrombectomie",
            "Biologie": "NFS, TP/TCA, INR, plaquettes, glycémie, ECG (FA)"
        },
        "fenetres_therapeutiques": {
            "Thrombolyse_IV": "Altéplase 0.9 mg/kg max 90 mg — jusqu'à 4h30",
            "Thrombectomie": "Jusqu'à 24h si tissu sauvable (IRM DAWN/DEFUSE)"
        },
        "contre_indications_lyse": [
            "AVC hémorragique",
            "Chirurgie < 14j",
            "INR > 1.7 ou plaquettes < 100 G/L",
            "HTA non contrôlée > 185/110"
        ]
    },

    "meningite": {
        "titre": "Méningite Bactérienne Aiguë",
        "definition": "Infection des méninges — urgence vitale",
        "triade_classique": ["Fièvre", "Raideur de nuque", "Céphalées en casque"],
        "autres_signes": [
            "Photophobie, phonophobie",
            "Vomissements en jet",
            "Purpura fulminans (méningocoque)",
            "Signes de Kernig et Brudzinski",
            "Trouble de conscience (Glasgow)"
        ],
        "examens": {
            "PL": "Ponction lombaire : cellularité, protéines, glucose, bactériologie",
            "LCR_bacterien": "Trouble, protéines > 1 g/L, glycorachie basse, PNN > 1000/mm3",
            "TDM_cérébral": "AVANT PL si : trouble de conscience, signe focal, HTIC",
            "Hémocultures": "2 séries avant ATB",
            "NFS_CRP_PCT": "Hyperleucocytose, CRP +++, PCT > 10"
        },
        "traitement_immediat": [
            "ATB SANS DÉLAI — ne pas attendre PL si délai > 30 min",
            "Ceftriaxone 2g IV toutes les 12h (adulte)",
            "Dexaméthasone 10 mg IV avant ou avec la 1ère dose ATB",
            "Remplissage si hypotension",
            "Isolement gouttelettes"
        ]
    },

    # ─── ENDOCRINOLOGIE ──────────────────────────────────────
    "acidocetose_diabetique": {
        "titre": "Acidocétose Diabétique (ACD)",
        "definition": "Complication aiguë du diabète — carence insulinique",
        "symptomes": [
            "Polyurie, polydipsie",
            "Douleurs abdominales",
            "Nausées, vomissements",
            "Dyspnée de Kussmaul",
            "Haleine cétonique (pomme)",
            "Déshydratation, confusion"
        ],
        "biologie_cle": {
            "Glycémie": "> 14 mmol/L (> 2.5 g/L)",
            "pH": "< 7.30",
            "Bicarbonates": "< 15 mmol/L",
            "Cétonémie": "> 3 mmol/L ou cétonurie +++",
            "Potassium": "Variable (↑ au début puis ↓ sous insuline)"
        },
        "traitement": [
            "Remplissage : NaCl 0.9% — 1L/h les 2 premières heures",
            "Insuline : 0.1 UI/kg/h IVSE (PAS de bolus)",
            "Surveillance K+ toutes les 2h — substituer si K+ < 4 mmol/L",
            "Objectif : glycémie ↓ de 3-5 mmol/L/h",
            "Bicarbonates IV seulement si pH < 7.0"
        ]
    },

    # ─── INFECTIOLOGIE ───────────────────────────────────────
    "paludisme": {
        "titre": "Paludisme / Malaria (Plasmodium falciparum)",
        "definition": "Parasitose à Plasmodium — urgence en zone endémique",
        "symptomes": [
            "Fièvre périodique (tierce, quarte)",
            "Frissons, sueurs profuses",
            "Céphalées, arthralgies",
            "Nausées, vomissements",
            "Anémie, ictère"
        ],
        "formes_graves": [
            "Neuropaludisme (convulsions, coma)",
            "SDRA / défaillance multi-viscérale",
            "Hypoglycémie profonde",
            "Acidose métabolique"
        ],
        "examens": {
            "GE_Frottis": "Goutte épaisse + frottis sanguin — Gold standard",
            "TDR": "Test de diagnostic rapide (antigènes HRP2)",
            "NFS": "Anémie, thrombopénie",
            "Bilan_hepato_renal": "SGOT, SGPT, bilirubine, créatinine"
        },
        "traitement_grave": [
            "Artésunate IV : 2.4 mg/kg à H0, H12, H24, puis 1×/j",
            "Quinine IV si artésunate indisponible : 20 mg/kg en 4h puis 10 mg/kg/8h",
            "Surveillance glycémie (hypoglycémie sous quinine)",
            "Transfusion si Hb < 7 g/dL avec hypoxie"
        ]
    },

    # ─── GASTRO-HÉPATOLOGIE ──────────────────────────────────
    "pancreatite_aigue": {
        "titre": "Pancréatite Aiguë Sévère",
        "definition": "Inflammation pancréatique aiguë — 20% forme sévère",
        "symptomes": [
            "Douleur épigastrique intense irradiant en ceinture",
            "Nausées, vomissements",
            "Défense / contracture abdominale",
            "Signe de Mayo-Robson",
            "Fièvre si nécrose infectée"
        ],
        "biologie": {
            "Lipasémie": "> 3× la normale = diagnostic (> 600 UI/L)",
            "NFS": "Hyperleucocytose (nécrose)",
            "Calcium": "Hypocalcémie (mauvais pronostic)",
            "CRP": "> 150 mg/L à 48h = sévère"
        },
        "score_Ranson": {
            "admission": "Âge > 55, GB > 16G/L, Glycémie > 11, LDH > 350, SGOT > 250",
            "a_48h": "Chute Ht > 10%, Urée ↑ > 1.8, Ca < 2, PaO2 < 60, Base Excess < -4, Séquestration > 6L",
            "interpretation": "≥ 3 critères = sévère (mortalité ↑)"
        },
        "traitement": [
            "Remplissage agressif : Ringer Lactate 250-500 mL/h les 12 premières heures",
            "Jeûne — nutrition entérale précoce < 48h (NE jéjunale)",
            "Antalgie : Morphine ou kétamine",
            "ATB seulement si nécrose infectée prouvée",
            "TDM avec injection à 72h si aggravation (score Balthazar)"
        ]
    },

    # ─── HÉMATOLOGIE ─────────────────────────────────────────
    "civd": {
        "titre": "Coagulation Intravasculaire Disséminée (CIVD)",
        "definition": "Activation systémique de la coagulation — urgence vitale",
        "causes": ["Sepsis", "Choc", "Traumatisme sévère", "Obstetrical (HRP, embolie amniotique)", "Cancer"],
        "symptomes": [
            "Hémorragies multiples (IV, cutanées, digestives)",
            "ET/OU thromboses (nécrose cutanée, ischémie)"
        ],
        "biologie": {
            "TP": "< 50%",
            "TCA": "Allongé",
            "Fibrinogène": "< 1 g/L",
            "D-dimères": "> 2000 µg/L",
            "Plaquettes": "< 100 G/L (chute > 50%)"
        },
        "score_ISTH": {
            "interpretation": "≥ 5 = CIVD manifeste",
            "calcul": "Plaquettes (<100=1, <50=2) + Fibrinogène(<1=1) + TP(>6s=1, >9s=2) + D-dimères(fort=2)"
        },
        "traitement": [
            "Traiter la CAUSE en priorité",
            "PFC si saignement actif : 15-20 mL/kg",
            "Plaquettes si < 50 G/L avec saignement",
            "Fibrinogène si < 1.5 g/L : 2-4g IV",
            "Acide tranexamique si composante fibrinolytique dominante",
            "Héparine seulement si prédominance thrombotique"
        ]
    }
}

# ══════════════════════════════════════════════════════════════
#  EXAMENS COMPLÉMENTAIRES — Interprétation
# ══════════════════════════════════════════════════════════════

EXAMENS = {
    "NFS": {
        "titre": "Numération Formule Sanguine",
        "parametres": {
            "Hémoglobine": {"normale": "13-17 g/dL (H), 12-16 g/dL (F)",
                            "critique_bas": "< 7 g/dL → transfusion",
                            "critique_haut": "> 20 g/dL → polyglobulie"},
            "Leucocytes": {"normale": "4-10 G/L",
                           "critique_bas": "< 1 G/L → neutropénie profonde (risque infection)",
                           "critique_haut": "> 30 G/L → infection sévère / leucémie"},
            "Plaquettes": {"normale": "150-400 G/L",
                           "critique_bas": "< 20 G/L → risque hémorragique spontané",
                           "critique_haut": "> 1000 G/L → thrombocytose"},
            "PNN": {"normale": "1.8-7.5 G/L",
                    "bas": "< 1 G/L = neutropénie sévère",
                    "eleve": "> 10 G/L = infection bactérienne / stress"}
        }
    },

    "bilan_coagulation": {
        "titre": "Bilan de Coagulation",
        "parametres": {
            "TP": {"normale": "70-100% ou INR 0.8-1.2",
                   "interpretation": "< 50% = CIVD / IHC / surdosage AVK"},
            "TCA": {"normale": "< 1.3× témoin (< 38 sec)",
                    "interpretation": "Allongé = hémophilie, CIVD, héparine, AVK"},
            "Fibrinogène": {"normale": "2-4 g/L",
                            "interpretation": "< 1 g/L = CIVD sévère / IHC"},
            "D-dimères": {"normale": "< 0.5 µg/mL",
                          "interpretation": "> 0.5 = EP, TVP, CIVD, sepsis, K"}
        }
    },

    "gazometrie": {
        "titre": "Gazométrie Artérielle (GDS)",
        "parametres": {
            "pH": {"normale": "7.35-7.45",
                   "bas": "< 7.35 = ACIDOSE",
                   "haut": "> 7.45 = ALCALOSE"},
            "PaO2": {"normale": "80-100 mmHg (FiO2 21%)",
                     "hypoxemie": "< 60 mmHg = hypoxémie sévère — O2 urgent"},
            "PaCO2": {"normale": "35-45 mmHg",
                      "bas": "< 35 = hyperventilation / alcalose respiratoire",
                      "haut": "> 45 = hypoventilation / acidose respiratoire"},
            "HCO3": {"normale": "22-26 mmol/L",
                     "bas": "< 22 = acidose métabolique",
                     "haut": "> 26 = alcalose métabolique"},
            "BE": {"normale": "-2 à +2 mmol/L",
                   "bas": "< -5 = acidose métabolique sévère"}
        },
        "interpretation_rapide": {
            "acidose_respiratoire": "pH ↓ + PaCO2 ↑ → insuffisance respiratoire",
            "acidose_metabolique": "pH ↓ + HCO3 ↓ → sepsis, IR, ACD, intox",
            "alcalose_respiratoire": "pH ↑ + PaCO2 ↓ → hyperventilation, embolie",
            "alcalose_metabolique": "pH ↑ + HCO3 ↑ → vomissements, diurétiques"
        }
    },

    "bilan_infectieux": {
        "titre": "Bilan Infectieux",
        "parametres": {
            "CRP": {"normale": "< 10 mg/L",
                    "interpretation": "> 100 = infection / inflammation active"},
            "Procalcitonine": {"normale": "< 0.1 µg/L",
                               "interpretation": {
                                   "0.1-0.5": "Infection peu probable",
                                   "0.5-2": "Infection possible",
                                   "> 2": "Infection bactérienne probable",
                                   "> 10": "Sepsis / choc septique probable"
                               }},
            "Hémocultures": {"delai": "Résultat en 24-72h",
                             "indication": "Toute fièvre > 38.5°C ou frissons ou suspicion sepsis"},
            "NFS_PNN": {"interpretation": "Hyperleucocytose PNN = infection bactérienne"}
        }
    },

    "bilan_hepatique": {
        "titre": "Bilan Hépatique",
        "parametres": {
            "ASAT_SGOT": {"normale": "< 40 UI/L",
                          "interpretation": "> 10× = hépatite aiguë / nécrose"},
            "ALAT_SGPT": {"normale": "< 40 UI/L",
                          "interpretation": "↑ isolée = hépatite cytolytique"},
            "Bilirubine_totale": {"normale": "< 17 µmol/L",
                                  "interpretation": "> 34 = ictère clinique"},
            "GGT": {"normale": "< 55 UI/L (H), < 38 (F)",
                    "interpretation": "↑ = cholestase, alcool, médicaments"},
            "PAL": {"normale": "< 120 UI/L",
                    "interpretation": "↑ = cholestase, maladie osseuse"},
            "Albumine": {"normale": "35-52 g/L",
                         "interpretation": "< 25 = IHC sévère / dénutrition"}
        }
    },

    "bilan_renal": {
        "titre": "Bilan Rénal",
        "parametres": {
            "Créatinine": {"normale": "53-115 µmol/L (H), 44-97 (F)",
                           "IRA": {
                               "stade1": "× 1.5-2 de base ou ↑ > 26.5 µmol/L",
                               "stade2": "× 2-3 de base",
                               "stade3": "× 3 de base ou > 353 µmol/L"
                           }},
            "Urée": {"normale": "2.5-8.3 mmol/L",
                     "interpretation": "> 20 = IRA sévère / urémie"},
            "DFG": {"calcul": "CKD-EPI ou MDRD",
                    "interpretation": "< 15 = insuffisance rénale terminale"},
            "Kaliémie": {"normale": "3.5-5.0 mmol/L",
                         "critique": "< 3.0 ou > 6.0 = urgence"},
            "Natriémie": {"normale": "136-145 mmol/L",
                          "critique": "< 120 ou > 155 = urgence neurologique"}
        }
    },

    "troponine": {
        "titre": "Troponine (cTnI ou cTnT)",
        "valeurs": {
            "normale": "< 99e percentile selon laboratoire",
            "TnT_hs": "Normale < 14 ng/L",
            "TnI_hs": "Normale < 26 ng/L (H), < 16 ng/L (F)"
        },
        "interpretation": {
            "elevation_aigue": "IDM si ↑ + cinétique positive (× 3 en 3h)",
            "elevation_chronique": "IC, myocardite, EP, sepsis, IRT",
            "cinetique": "Début ↑ à 3h, pic 12-24h, normalisation en 1-2 semaines"
        }
    },

    "ecg": {
        "titre": "Électrocardiogramme (ECG 12 dérivations)",
        "interpretation_rapide": {
            "rythme": "P avant chaque QRS? Régulier?",
            "FC": "300 / nb de grands carreaux R-R",
            "axe": "Normal: -30° à +90°",
            "PR": "Normal: 120-200ms (3-5 petits carreaux)",
            "QRS": "Normal: < 120ms (3 petits carreaux)",
            "QT": "Normal: < 440ms (H), < 460ms (F)"
        },
        "anomalies_urgentes": {
            "STEMI": "Sus-décalage ST ≥ 1mm dans ≥ 2 dérivations contiguës",
            "FA": "Absence onde P, intervalles RR irréguliers",
            "TSVP": "Tachycardie QRS fins > 150 bpm",
            "TV": "Tachycardie QRS larges > 120ms à > 100 bpm",
            "BAV3": "Dissociation auriculo-ventriculaire complète",
            "WPW": "PR court + onde delta (pré-excitation)"
        }
    }
}

# ══════════════════════════════════════════════════════════════
#  SYMPTÔMES — Guide diagnostique
# ══════════════════════════════════════════════════════════════

SYMPTOMES = {
    "dyspnee": {
        "titre": "Dyspnée — Approche diagnostique",
        "urgences_a_eliminer": [
            "Œdème aigu du poumon (OAP)",
            "Embolie pulmonaire",
            "Pneumothorax",
            "SDRA",
            "Anaphylaxie",
            "Tamponnade"
        ],
        "bilan_initial": ["SpO2", "FR", "PA", "ECG", "Radio thorax", "GDS", "BNP", "D-dimères"],
        "orientation": {
            "SpO2_basse_creps_bilatéraux": "→ OAP / Pneumonie bilatérale",
            "SpO2_basse_asymétrique": "→ Pneumothorax / Épanchement",
            "Dyspnee_brutale_douleur": "→ EP / Pneumothorax",
            "Sifflement": "→ Asthme / BPCO décompensée"
        }
    },

    "fievre": {
        "titre": "Fièvre — Approche en REA",
        "definition": "T° > 38.3°C en REA (38°C en pédiatrie)",
        "causes_infectieuses": [
            "Pneumonie, bronchite",
            "Infection urinaire",
            "Bactériémie / Sepsis",
            "Méningite",
            "Endocardite",
            "Infection sur cathéter"
        ],
        "causes_non_infectieuses": [
            "Phlébite / EP",
            "CIVD",
            "Médicaments (fièvre médicamenteuse)",
            "Syndrome inflammatoire post-opératoire"
        ],
        "bilan": ["Hémocultures ×2", "ECBU", "NFS", "CRP/PCT", "Radiographie thorax"],
        "seuils_alarme": "PCT > 2 ng/mL + hémocultures positives → sepsis confirmé"
    },

    "douleur_thoracique": {
        "titre": "Douleur Thoracique — Diagnostics à ne pas manquer",
        "urgences_vitales": {
            "IDM": "Constrictive, irradiation bras, ECG + troponine",
            "EP": "Brutale, dyspnée, D-dimères + angio-TDM",
            "Dissection_aortique": "Déchirure, irradiation dorsale, asymétrie PA",
            "Pneumothorax": "Brutale, unilatérale, murmure vésiculaire absent"
        },
        "bilan_systematique": ["ECG 12D immédiat", "Troponine", "D-dimères", "Radio thorax", "GDS"]
    },

    "conscience_alteree": {
        "titre": "Trouble de Conscience — Approche rapide",
        "acronyme_AEIOU_TIPS": {
            "A": "Alcool",
            "E": "Épilepsie / Encéphalopathie",
            "I": "Insuline (hypoglycémie)",
            "O": "Opioïdes / Overdose",
            "U": "Urémie",
            "T": "Traumatisme crânien",
            "I": "Infection (méningite, encéphalite)",
            "P": "Psychiatrie / Psychotropes",
            "S": "Stroke (AVC) / Sepsis"
        },
        "reflexe_DEXTRO": "Dextro capillaire IMMÉDIAT devant tout trouble de conscience",
        "bilan_urgence": [
            "Glycémie capillaire",
            "ECG",
            "Glasgow",
            "TDM cérébral sans injection",
            "Toxicologie urinaire",
            "Ionogramme, urée, créatinine, GDS"
        ]
    },

    "choc": {
        "titre": "État de Choc — Classification et prise en charge",
        "types": {
            "Choc_distributif": "Sepsis (fièvre, CRP élevée, foyer infectieux)",
            "Choc_cardiogenique": "OAP, IDM, arythmie (cœur défaillant)",
            "Choc_hypovolemique": "Hémorragie, déshydratation (veines plates)",
            "Choc_obstructif": "EP, tamponnade, pneumothorax compressif"
        },
        "criteres": [
            "PAM < 65 mmHg OU",
            "Lactates > 2 mmol/L OU",
            "Marbrures, oligurie, confusion",
            "Tachycardie > 100 bpm"
        ],
        "bilan_differentiel": ["Echo cœur", "Radio thorax", "PVC", "Lactates", "Hémocultures"],
        "traitement_initial_commun": [
            "Voie veineuse centrale (VVC)",
            "Remplissage 500 mL cristalloïdes si pas ICA",
            "Réévaluation après chaque 250 mL",
            "Noradrénaline si PAM < 65 mmHg malgré remplissage"
        ]
    }
}

# ══════════════════════════════════════════════════════════════
#  SIGNES VITAUX ÉTENDUS — Interprétation complète
# ══════════════════════════════════════════════════════════════

SIGNES_VITAUX_ETENDUS = {
    "FC": {
        "normale": "60-100 bpm",
        "bradycardie": {
            "valeur": "< 60 bpm",
            "urgence": "< 40 bpm",
            "causes": ["Médicaments (bêtabloquants, digoxine)", "BAV", "Hypothyroïdie", "IDM inférieur"],
            "traitement_urgence": "Atropine 0.5 mg IV (max 3 mg) → pace-maker externe"
        },
        "tachycardie": {
            "valeur": "> 100 bpm",
            "urgence": "> 150 bpm",
            "causes": ["Fièvre", "Douleur", "Hypovolémie", "Anémie", "EP", "FA"],
            "traitement_urgence": "CVE si instable, amiodarone si stable"
        }
    },
    "PA": {
        "normale": "120/80 mmHg (PAM 70-100)",
        "hypotension": {
            "definition": "PAS < 90 mmHg ou PAM < 65 mmHg",
            "urgence": "PAM < 50 mmHg",
            "causes": ["Sepsis", "Hémorragie", "IDM", "EP", "Tamponnade"],
            "traitement": "Remplissage → Noradrénaline"
        },
        "hypertension": {
            "definition": "> 140/90 mmHg",
            "urgence_HTA": "> 180/110 avec organe cible atteint",
            "causes": ["HTA essentielle", "Insuffisance rénale", "Phéochromocytome"],
            "traitement_urgence": "Nicardipine IVSE ou Labetalol IV"
        }
    },
    "SpO2": {
        "normale": "95-100%",
        "hypoxemie_legere": "91-94% → O2 masque simple 5-8 L/min",
        "hypoxemie_moderee": "86-90% → O2 haute concentration ou VNI",
        "hypoxemie_severe": "< 85% → VNI ou intubation urgente",
        "piege": "SpO2 normale possible en intoxication CO (CO-Hb)"
    },
    "FR": {
        "normale": "12-20/min",
        "tachypnee": "> 20/min (signe précoce de détresse)",
        "urgence": "> 30/min ou < 8/min",
        "NEWS2_score": {
            "≤8": "Bradypnée sévère — score 3",
            "9-11": "Score 1",
            "12-20": "Normal — score 0",
            "21-24": "Score 2",
            "≥25": "Tachypnée sévère — score 3"
        }
    },
    "Temperature": {
        "normale": "36.5-37.5°C",
        "hypothermie_severe": "< 32°C → réchauffement actif (couverture chauffante, liquides chauds)",
        "hypothermie_moderee": "32-35°C",
        "fievre": "38-39°C",
        "hyperthermie": "> 40°C → refroidissement actif (paracétamol + eau froide)",
        "urgence_thermique": "> 41.5°C — coup de chaleur — urgence vitale"
    },
    "Diurese": {
        "normale": "0.5-1 mL/kg/h (35-70 mL/h pour 70 kg)",
        "oligurie": "< 0.5 mL/kg/h",
        "oligurie_severe": "< 0.3 mL/kg/h",
        "anurie": "< 100 mL/24h",
        "interpretation": {
            "oligurie_fonctionnelle": "Remplissage → diurèse reprend",
            "oligurie_organique": "Pas de réponse au remplissage → IRA",
            "test_diuretique": "Furosémide 1-2 mg/kg — si pas de réponse = IRA organique"
        }
    }
}
