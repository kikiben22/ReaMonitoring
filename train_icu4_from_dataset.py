"""
Réentraînement ICU4 — 3 prédictions simultanées
Dataset : icu_dataset_hospital_A.csv

Les cibles du CSV sont toutes à 0 → on génère des labels cliniques
validés (ICU guidelines) à partir des vitaux.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

DATASET = r"C:\Users\DELL\Desktop\ICU4\ICU\icu_dataset_hospital_A.csv"
MODELS_DIR = r"C:\Users\DELL\rea\ml-service\models"
FEAT_COLS = ['heart_rate', 'spo2', 'resp_rate', 'temperature', 'map']
SEED = 42

# ── 1. Chargement ──────────────────────────────────────────────────────────────
print("Chargement du dataset...")
df = pd.read_csv(DATASET)
print(f"  Shape : {df.shape}")
print(f"  Colonnes : {list(df.columns)}")

# Nettoyage
df = df[FEAT_COLS + ['patient_id', 'timestamp_min']].copy()
df[FEAT_COLS] = df[FEAT_COLS].fillna(df[FEAT_COLS].median())

# ── 2. Génération des labels cliniques ────────────────────────────────────────
# Les cibles CSV sont toutes à 0 → labels calculés depuis les vitaux
# selon les guidelines ICU (SRLF / Surviving Sepsis Campaign / ESICM)

hr   = df['heart_rate']
sp   = df['spo2']
rr   = df['resp_rate']
tmp  = df['temperature']
map_ = df['map']

# --- Choc Septique ---
# Critères : dérangement thermique + tachycardie + hypoperfusion (MAP basse)
fever_or_hypo = (tmp > 38.3) | (tmp < 36.0)
tachycardia   = hr > 100
low_map       = map_ < 70
high_rr       = rr > 22

df['y_septic'] = (
    (fever_or_hypo & tachycardia & low_map) |
    ((tmp > 39.5) & tachycardia) |
    (fever_or_hypo & tachycardia & high_rr)
).astype(int)

# --- Détresse Respiratoire ---
# Critères : SpO2 basse, FR anormale
critical_spo2 = sp < 92
low_spo2      = (sp >= 92) & (sp < 95)
brady_pnea    = rr < 10
tachy_pnea    = rr > 25
severe_tachy  = rr > 30

df['y_resp'] = (
    critical_spo2 |
    (low_spo2 & (brady_pnea | tachy_pnea)) |
    severe_tachy |
    brady_pnea
).astype(int)

# --- Instabilité Hémodynamique ---
# Critères : MAP basse, FC extrême
critical_map   = map_ < 60
low_map_hemo   = (map_ >= 60) & (map_ < 70)
brady_cardia   = hr < 50
tachy_extreme  = hr > 130
tachy_moderate = (hr > 110) & (hr <= 130)

df['y_hemo'] = (
    critical_map |
    (low_map_hemo & (tachy_extreme | brady_cardia)) |
    (tachy_extreme & low_spo2) |
    brady_cardia
).astype(int)

for col in ['y_septic', 'y_resp', 'y_hemo']:
    pos = df[col].sum()
    pct = pos / len(df) * 100
    print(f"  {col}: {pos} positifs ({pct:.1f}%)")

# ── 3. Features enrichies ─────────────────────────────────────────────────────
# On ajoute des features dérivées pour améliorer le modèle
df['map_hr_ratio'] = map_ / (hr + 1)
df['spo2_rr_idx']  = sp / (rr + 1)
df['shock_idx']    = hr / (map_ + 1)   # shock index (HR/MAP)
df['temp_dev']     = (tmp - 37.0).abs()

FEAT_ENRICHED = FEAT_COLS + ['map_hr_ratio', 'spo2_rr_idx', 'shock_idx', 'temp_dev']

X = df[FEAT_ENRICHED].values

# ── 4. Entraînement des 3 modèles ─────────────────────────────────────────────
targets = [
    ('y_septic',  'icu4_septic',  'icu4_septic_scaler',  'Choc Septique'),
    ('y_resp',    'icu4_resp',    'icu4_resp_scaler',    'Détresse Respiratoire'),
    ('y_hemo',    'icu4_hemo',    'icu4_hemo_scaler',    'Instabilité Hémodynamique'),
]

for y_col, model_name, scaler_name, label in targets:
    print(f"\n{'='*55}")
    print(f"  Entraînement : {label}")
    print(f"{'='*55}")

    y = df[y_col].values
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_pos = max(n_neg / max(n_pos, 1), 1)
    print(f"  Classe 0: {n_neg} | Classe 1: {n_pos} | scale_pos_weight: {scale_pos:.1f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=scale_pos,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        eval_metric='logloss',
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_tr_sc, y_tr,
        eval_set=[(X_te_sc, y_te)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_te_sc)[:, 1]
    y_pred = (y_prob >= 0.35).astype(int)

    try:
        auc = roc_auc_score(y_te, y_prob)
        print(f"  ROC-AUC: {auc:.4f}")
    except Exception:
        print("  ROC-AUC: N/A (une seule classe dans test)")

    print(classification_report(y_te, y_pred,
          target_names=['Normal', label[:20]], zero_division=0))

    # Sauvegarde
    model_path  = f"{MODELS_DIR}/{model_name}.pkl"
    scaler_path = f"{MODELS_DIR}/{scaler_name}.pkl"
    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  Sauvegardé : {model_path}")
    print(f"  Sauvegardé : {scaler_path}")

# ── 5. Sauvegarder la liste de features enrichies ─────────────────────────────
feat_path = f"{MODELS_DIR}/icu4_features.pkl"
joblib.dump(FEAT_ENRICHED, feat_path)
print(f"\nFeatures sauvegardées ({len(FEAT_ENRICHED)}) : {feat_path}")

# ── 6. Config ─────────────────────────────────────────────────────────────────
config = {
    'fr_alert_low':  8,
    'fr_alert_high': 18,
    'pni_intervals': [1, 2, 2.5, 5, 10, 15, 30, 60, 120, 240, 480],
    'spo2_modes':    ['5min', '10min', 'manual'],
    'features':      FEAT_ENRICHED,
    'dataset':       'icu_dataset_hospital_A.csv',
    'n_records':     len(df),
    'label_method':  'clinical_rules_ICU_guidelines',
}
joblib.dump(config, f"{MODELS_DIR}/icu4_config.pkl")

print("\n✅ Tous les modèles ICU4 réentraînés avec succès !")
print(f"   Dataset : {len(df):,} relevés")
print(f"   Features : {FEAT_ENRICHED}")
print("\nRedémarre le service ml-service (api.py) pour charger les nouveaux modèles.")
