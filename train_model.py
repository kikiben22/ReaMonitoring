"""
ENTRAÎNEMENT DES MODÈLES IA — DATASETS RÉELS
Datasets utilisés:
  1. training_v2.csv            → WiDS Datathon 2020 (ICU mortality, 91 000 patients)
  2. triage_seed_dataset        → Triage (Risk Level prediction)
  3. clinical_data.csv          → Données cliniques chirurgicales
  4. icu_dataset_hospital_A.csv → ICU4 Alertes (choc septique, détresse resp., instab. hémodynamique)
Modèles: XGBoost + Random Forest + Gradient Boosting
Alertes ICU4:
  - FR (fréquence respiratoire) < 8 → APNÉE CRITIQUE
  - FR > 18 → TACHYPNÉE WARNING
  - SpO2 sonde déconnectée → OUT
  - PNI intervalles: 1,2,2.5,5,10,15,30 min, 1H,2H,4H,8H
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import joblib

np.random.seed(42)

# ── Chemins datasets ───────────────────────────────────────────────────────────
DATASETS_DIR = r'C:\Users\DELL\Desktop\ICU4'
WIDS_PATH    = os.path.join(DATASETS_DIR, 'TRAINNING', 'training_v2.csv')
TRIAGE_PATH  = os.path.join(DATASETS_DIR, 'TRIAGE', 'triage_seed_dataset_with_edges.csv')
NLP_PATH     = os.path.join(DATASETS_DIR, 'NLP', 'all.csv')
QA_PATH      = os.path.join(DATASETS_DIR, 'one_shot_data.csv')

# ── Features WiDS ICU ─────────────────────────────────────────────────────────
WIDS_VITALS = [
    'heart_rate_apache', 'map_apache', 'resprate_apache', 'temp_apache',
    'd1_heartrate_max', 'd1_heartrate_min',
    'd1_spo2_max', 'd1_spo2_min',
    'd1_sysbp_max', 'd1_sysbp_min',
    'd1_diasbp_max', 'd1_diasbp_min',
    'd1_mbp_max', 'd1_mbp_min',
    'd1_resprate_max', 'd1_resprate_min',
    'd1_temp_max', 'd1_temp_min',
]
WIDS_LABS = [
    'd1_glucose_max', 'd1_glucose_min',
    'd1_creatinine_max', 'd1_creatinine_min',
    'd1_bun_max', 'd1_bun_min',
    'd1_sodium_max', 'd1_sodium_min',
    'd1_potassium_max', 'd1_potassium_min',
    'd1_lactate_max', 'd1_lactate_min',
    'd1_wbc_max', 'd1_wbc_min',
    'd1_hematocrit_max', 'd1_hematocrit_min',
    'gcs_eyes_apache', 'gcs_motor_apache', 'gcs_verbal_apache',
]
WIDS_DEMO = ['age', 'bmi', 'elective_surgery', 'pre_icu_los_days']
WIDS_COMORBIDITIES = ['aids', 'cirrhosis', 'diabetes_mellitus', 'hepatic_failure',
                      'immunosuppression', 'leukemia', 'lymphoma', 'solid_tumor_with_metastasis']
WIDS_APACHE = ['apache_2_diagnosis', 'arf_apache', 'intubated_apache', 'ventilated_apache',
               'apache_4a_hospital_death_prob', 'apache_4a_icu_death_prob']

WIDS_FEATURES = WIDS_VITALS + WIDS_LABS + WIDS_DEMO + WIDS_COMORBIDITIES + WIDS_APACHE

# Features simplifiées compatibles avec l'API (build_feature_vector — 18 features)
API_FEATURES = ['heart_rate','spo2','systolic_bp','diastolic_bp','map',
                'resp_rate','temperature','glasgow','etco2','age','sex',
                'diabetes_mellitus','hypertension','cardiac_disease',
                'renal_disease','respiratory_disease','neurological','immunosuppression']

# ── 1. ENTRAÎNEMENT MORTALITÉ ICU (WiDS dataset — 91 713 patients) ─────────────
def train_mortality_model():
    print("\n" + "="*60)
    print("1. MODÈLE MORTALITÉ ICU — WiDS Datathon 2020")
    print("="*60)

    if not os.path.exists(WIDS_PATH):
        print(f"  WARN: {WIDS_PATH} non trouvé → données synthétiques")
        return train_mortality_synthetic()

    print(f"  Chargement {WIDS_PATH}...")
    df = pd.read_csv(WIDS_PATH, low_memory=False)
    print(f"  Dataset: {len(df):,} patients, {df.shape[1]} colonnes")

    if 'hospital_death' not in df.columns:
        print("  WARN: colonne hospital_death non trouvée → synthétique")
        return train_mortality_synthetic()

    y = df['hospital_death'].fillna(0).astype(int)
    print(f"  Mortalité: {y.sum():,} décès ({y.mean()*100:.1f}%)")

    # ── Mapper les colonnes WiDS → 18 features API ─────────────────────────────
    # Vitaux: utiliser les valeurs max/min du J1 (day 1) comme proxy
    def col(df, *names, default=np.nan):
        for n in names:
            if n in df.columns: return df[n]
        return pd.Series(default, index=df.index)

    feat = pd.DataFrame()
    feat['heart_rate']   = col(df, 'd1_heartrate_max','heart_rate_apache').fillna(90)
    feat['spo2']         = col(df, 'd1_spo2_min','d1_spo2_max').fillna(96)
    feat['systolic_bp']  = col(df, 'd1_sysbp_max','d1_sysbp_min').fillna(120)
    feat['diastolic_bp'] = col(df, 'd1_diasbp_max','d1_diasbp_min').fillna(70)
    feat['map']          = col(df, 'd1_mbp_max','map_apache').fillna(85)
    feat['resp_rate']    = col(df, 'd1_resprate_max','resprate_apache').fillna(18)
    feat['temperature']  = col(df, 'd1_temp_max','temp_apache').fillna(37)
    gcs_total = (col(df,'gcs_eyes_apache',default=2) +
                 col(df,'gcs_motor_apache',default=4) +
                 col(df,'gcs_verbal_apache',default=3)).clip(3, 15)
    feat['glasgow']      = gcs_total.fillna(14)
    feat['etco2']        = 38.0
    feat['age']          = col(df,'age',default=60).fillna(60)
    feat['sex']          = (col(df,'gender',default='F').fillna('F') == 'M').astype(int)
    # Comorbidités — colonnes WiDS directement disponibles
    feat['diabetes_mellitus']   = col(df,'diabetes_mellitus',default=0).fillna(0).astype(int)
    feat['hypertension']        = 0   # non disponible dans WiDS → 0
    feat['cardiac_disease']     = col(df,'cirrhosis',default=0).fillna(0).astype(int)  # proxy
    feat['renal_disease']       = 0
    feat['respiratory_disease'] = col(df,'immunosuppression',default=0).fillna(0).astype(int)  # proxy
    feat['neurological']        = 0
    feat['immunosuppression']   = col(df,'immunosuppression',default=0).fillna(0).astype(int)

    X = feat[API_FEATURES].values
    print(f"  Features: {len(API_FEATURES)} (format API) × {len(X):,} patients")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(X_train)
    X_test  = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    print("  Entraînement XGBoost (WiDS 91k)...")
    xgb = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=42, eval_metric='auc', verbosity=0, n_jobs=-1
    )
    xgb.fit(X_train_sc, y_train, eval_set=[(X_test_sc, y_test)], verbose=False)
    xgb_auc = roc_auc_score(y_test, xgb.predict_proba(X_test_sc)[:, 1])
    print(f"  AUC XGBoost: {xgb_auc:.4f}")

    print("  Entraînement Random Forest (WiDS 91k)...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_train_sc, y_train)
    rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test_sc)[:, 1])
    print(f"  AUC Random Forest: {rf_auc:.4f}")

    ens_proba = 0.55 * xgb.predict_proba(X_test_sc)[:, 1] + 0.45 * rf.predict_proba(X_test_sc)[:, 1]
    ens_auc   = roc_auc_score(y_test, ens_proba)
    print(f"  AUC Ensemble (WiDS): {ens_auc:.4f}")

    os.makedirs('models', exist_ok=True)
    joblib.dump(xgb,         'models/xgb_mortality.pkl')
    joblib.dump(rf,          'models/rf_mortality.pkl')
    joblib.dump(scaler,      'models/scaler.pkl')
    joblib.dump(imputer,     'models/imputer.pkl')
    joblib.dump(API_FEATURES,'models/features.pkl')
    print(f"  Modèles WiDS sauvegardés (AUC={ens_auc:.4f})")
    return ens_auc


def train_mortality_synthetic():
    """Fallback: données synthétiques si WiDS non disponible"""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=10000, n_features=18, weights=[0.85, 0.15], random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    xgb = XGBClassifier(n_estimators=200, random_state=42, verbosity=0)
    xgb.fit(X_tr, y_train)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_train)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_tr, y_train)
    auc = roc_auc_score(y_test, xgb.predict_proba(X_te)[:, 1])
    FEATURES_SYN = ['heart_rate','spo2','systolic_bp','diastolic_bp','map','resp_rate',
                    'temperature','glasgow','etco2','age','sex','diabetes','hypertension',
                    'cardiac_disease','renal_disease','respiratory_disease','neurological','immunocompromised']
    os.makedirs('models', exist_ok=True)
    joblib.dump(xgb, 'models/xgb_mortality.pkl')
    joblib.dump(rf,  'models/rf_mortality.pkl')
    joblib.dump(gb,  'models/gb_gravity.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(SimpleImputer(strategy='median'), 'models/imputer.pkl')
    joblib.dump(FEATURES_SYN, 'models/features.pkl')
    print(f"  AUC synthétique: {auc:.4f}")
    return auc


# ── 2. MODÈLE TRIAGE ──────────────────────────────────────────────────────────
def train_triage_model():
    print("\n" + "="*60)
    print("2. MODÈLE TRIAGE — Risk Level Prediction")
    print("="*60)

    if not os.path.exists(TRIAGE_PATH):
        print(f"  WARN: {TRIAGE_PATH} non trouvé → skip")
        return

    df = pd.read_csv(TRIAGE_PATH, low_memory=False)
    print(f"  Dataset: {len(df):,} patients")

    if 'Risk_Level' not in df.columns:
        print("  WARN: colonne Risk_Level absente → skip")
        return

    triage_features = ['Age', 'Systolic_BP', 'Heart_Rate', 'Body_Temperature_C',
                       'Respiratory_Rate', 'SpO2']
    available = [f for f in triage_features if f in df.columns]
    if len(available) < 3:
        print("  WARN: features insuffisantes → skip")
        return

    df_clean = df[available + ['Risk_Level']].dropna(subset=['Risk_Level'])
    X = df_clean[available].fillna(df_clean[available].median())
    le = LabelEncoder()
    y = le.fit_transform(df_clean['Risk_Level'].astype(str))
    print(f"  Classes: {list(le.classes_)} — {len(df_clean):,} patients")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler_t = StandardScaler()
    X_tr = scaler_t.fit_transform(X_train)
    X_te = scaler_t.transform(X_test)

    gb = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42)
    gb.fit(X_tr, y_train)
    acc = gb.score(X_te, y_test)
    print(f"  Accuracy Triage: {acc:.4f}")

    joblib.dump(gb,         'models/triage_model.pkl')
    joblib.dump(scaler_t,   'models/triage_scaler.pkl')
    joblib.dump(le,         'models/triage_le.pkl')
    joblib.dump(available,  'models/triage_features.pkl')
    print(f"  Modèle triage sauvegardé")


# ── 3. INDEX NLP — Extraction entités médicales ───────────────────────────────
def build_nlp_index():
    print("\n" + "="*60)
    print("3. NLP INDEX — Extraction entités médicales")
    print("="*60)

    if not os.path.exists(NLP_PATH):
        print(f"  WARN: {NLP_PATH} non trouvé → skip")
        return

    # Lire les données NLP (texte | BIO tags)
    df = pd.read_csv(NLP_PATH, header=None, names=['text', 'bio_tags'])
    df = df.dropna(subset=['text'])
    print(f"  {len(df):,} notes cliniques chargées")

    # Construire un dictionnaire de patterns médicaux depuis les notes
    medical_terms = set()
    for text in df['text'].head(500):
        if isinstance(text, str):
            # Extraire mesures numériques médicales (ex: 48 mmHg, 20/150)
            import re
            nums = re.findall(r'\b\d+(?:\.\d+)?(?:\s*(?:mmHg|bpm|%|°C|mg/dL|mmol|mcg|UI))?\b', text)
            medical_terms.update(nums)

    # Sauvegarder les notes pour RAG
    sample = df.head(200)[['text']].reset_index(drop=True)
    sample.to_csv('models/nlp_notes.csv', index=False)
    joblib.dump(list(medical_terms)[:500], 'models/medical_terms.pkl')
    print(f"  {len(sample)} notes sauvegardées pour RAG")
    print(f"  {len(medical_terms)} termes médicaux indexés")


# ── 4. INDEX Q&A CLINIQUE ──────────────────────────────────────────────────────
def build_qa_index():
    print("\n" + "="*60)
    print("4. Q&A INDEX — Questions cliniques")
    print("="*60)

    if not os.path.exists(QA_PATH):
        print(f"  WARN: {QA_PATH} non trouvé → skip")
        return

    df = pd.read_csv(QA_PATH, low_memory=False)
    print(f"  {len(df):,} Q&A chargés")

    # Garder les colonnes utiles
    cols = ['Patient Note', 'Question', 'Ground Truth Answer', 'Ground Truth Explanation', 'Calculator Name']
    available = [c for c in cols if c in df.columns]
    df_qa = df[available].dropna(subset=['Patient Note', 'Question'] if all(c in df.columns for c in ['Patient Note','Question']) else available[:2])
    df_qa.to_csv('models/qa_index.csv', index=False)
    print(f"  {len(df_qa)} Q&A sauvegardés dans models/qa_index.csv")


# ── 5. MODÈLES ALERTES ICU4 — Hôpital A ──────────────────────────────────────
ICU4_PATH = r'C:\Users\DELL\Desktop\ICU4\ICU\icu_dataset_hospital_A.csv'

# Seuils d'alerte FR (fréquence respiratoire)
FR_ALERT_LOW  = 8   # < 8  → Apnée / Bradypnée critique
FR_ALERT_HIGH = 18  # > 18 → Tachypnée warning

# Intervalles PNI disponibles (en minutes)
PNI_INTERVALS = [1, 2, 2.5, 5, 10, 15, 30, 60, 120, 240, 480]

# Modes SpO2
SPO2_MODES = ['5min', '10min', 'manual']

def train_icu4_alert_models():
    print("\n" + "="*60)
    print("5. MODÈLES ALERTES ICU4 — Hôpital A")
    print("="*60)

    if not os.path.exists(ICU4_PATH):
        print(f"  WARN: {ICU4_PATH} non trouvé → skip")
        return

    df = pd.read_csv(ICU4_PATH, low_memory=False)
    print(f"  Dataset: {len(df):,} relevés, {df.shape[1]} colonnes")

    feature_cols = ['heart_rate', 'spo2', 'resp_rate', 'temperature', 'map']
    available = [c for c in feature_cols if c in df.columns]
    if len(available) < 3:
        print("  WARN: features insuffisantes → skip")
        return

    # Enrichir avec indicateurs d'alerte FR
    df['fr_alert_low']  = (df['resp_rate'] < FR_ALERT_LOW).astype(int)
    df['fr_alert_high'] = (df['resp_rate'] > FR_ALERT_HIGH).astype(int)
    df['spo2_critical'] = (df['spo2'] < 90).astype(int)

    targets = {
        'risk_septic_shock':    'models/icu4_septic.pkl',
        'risk_resp_failure':    'models/icu4_resp.pkl',
        'risk_hemo_instability':'models/icu4_hemo.pkl',
    }

    X = df[available].fillna(df[available].median())

    os.makedirs('models', exist_ok=True)

    for target, model_path in targets.items():
        if target not in df.columns:
            print(f"  WARN: colonne {target} absente → skip")
            continue

        y = df[target].fillna(0).astype(int)
        pos_count = y.sum()
        neg_count = (y == 0).sum()
        print(f"  {target}: {pos_count:,} positifs / {len(y):,} total ({y.mean()*100:.2f}%)")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        scaler_i = StandardScaler()
        X_tr = scaler_i.fit_transform(X_train)
        X_te  = scaler_i.transform(X_test)

        scale_pos = neg_count / max(pos_count, 1)

        model = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pos,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric='auc', verbosity=0, n_jobs=-1
        )
        model.fit(X_tr, y_train, eval_set=[(X_te, y_test)], verbose=False)

        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_te)[:, 1])
            print(f"  AUC {target}: {auc:.4f}")
        except Exception:
            print(f"  AUC {target}: N/A (classe unique?)")

        joblib.dump(model,   model_path)
        joblib.dump(scaler_i, model_path.replace('.pkl', '_scaler.pkl'))

    joblib.dump(available,    'models/icu4_features.pkl')
    joblib.dump({
        'fr_alert_low':  FR_ALERT_LOW,
        'fr_alert_high': FR_ALERT_HIGH,
        'pni_intervals': PNI_INTERVALS,
        'spo2_modes':    SPO2_MODES,
    }, 'models/icu4_config.pkl')

    print("  Modèles ICU4 sauvegardés")


# ── MAIN ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🤖 REA-AI TRAINING PIPELINE")
    print("Datasets:", DATASETS_DIR)

    os.makedirs('models', exist_ok=True)

    auc = train_mortality_model()
    train_triage_model()
    build_nlp_index()
    build_qa_index()

    train_icu4_alert_models()

    print("\n" + "="*60)
    print("ENTRAÎNEMENT TERMINÉ")
    print(f"  Mortalité ICU AUC : {auc:.4f}")
    print("  Modèles dans : ./models/")
    print("="*60)
    print("\nLancer le service: python api.py")
