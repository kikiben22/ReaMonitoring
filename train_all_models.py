"""
ENTRAÎNEMENT COMPLET — REA-AI
Datasets réels:
  1. training_v2.csv        → WiDS 2020 (mortalité ICU, 91k patients)
  2. triage_seed_dataset    → Triage (Risk Level + Département)
  3. icu_dataset_hospital_A → ICU temps réel (choc septique, insuff. resp., instabilité hémo)
"""
import os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report, accuracy_score
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

np.random.seed(42)

# ── Chemins ───────────────────────────────────────────────────────────────────
BASE = r'C:\Users\DELL\Desktop\ICUDATA'
WIDS_PATH   = os.path.join(BASE, 'TRAINNING', 'training_v2.csv')
TRIAGE_PATH = os.path.join(BASE, 'TRIAGE', 'triage_seed_dataset_with_edges.csv')
ICU_PATH    = os.path.join(BASE, 'ICU', 'icu_dataset_hospital_A.csv')
MODELS_DIR  = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. MORTALITÉ ICU — WiDS 2020
# ═══════════════════════════════════════════════════════════════════════════════
def train_mortality():
    print("\n" + "="*60)
    print("1. MORTALITÉ ICU — WiDS Datathon 2020")
    print("="*60)

    if not os.path.exists(WIDS_PATH):
        print(f"  WARN: {WIDS_PATH} non trouvé → skip")
        return None

    df = pd.read_csv(WIDS_PATH, low_memory=False)
    print(f"  {len(df):,} patients chargés")

    target = 'hospital_death'
    if target not in df.columns:
        print(f"  WARN: colonne '{target}' absente → skip")
        return None

    y = df[target].fillna(0).astype(int)
    print(f"  Mortalité: {y.sum():,} décès ({y.mean()*100:.1f}%)")

    FEATURES = [
        'heart_rate_apache', 'map_apache', 'resprate_apache', 'temp_apache',
        'd1_heartrate_max', 'd1_heartrate_min',
        'd1_spo2_max', 'd1_spo2_min',
        'd1_sysbp_max', 'd1_sysbp_min',
        'd1_diasbp_max', 'd1_diasbp_min',
        'd1_mbp_max', 'd1_mbp_min',
        'd1_resprate_max', 'd1_resprate_min',
        'd1_temp_max', 'd1_temp_min',
        'd1_glucose_max', 'd1_glucose_min',
        'd1_creatinine_max', 'd1_creatinine_min',
        'd1_bun_max', 'd1_bun_min',
        'd1_lactate_max', 'd1_lactate_min',
        'd1_wbc_max', 'd1_wbc_min',
        'd1_hematocrit_max', 'd1_hematocrit_min',
        'gcs_eyes_apache', 'gcs_motor_apache', 'gcs_verbal_apache',
        'age', 'bmi', 'elective_surgery', 'pre_icu_los_days',
        'aids', 'cirrhosis', 'diabetes_mellitus', 'hepatic_failure',
        'immunosuppression', 'leukemia', 'lymphoma', 'solid_tumor_with_metastasis',
        'arf_apache', 'intubated_apache', 'ventilated_apache',
        'apache_4a_hospital_death_prob', 'apache_4a_icu_death_prob',
    ]
    available = [f for f in FEATURES if f in df.columns]
    print(f"  Features: {len(available)}/{len(FEATURES)} disponibles")

    X = df[available].copy()
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    print("  Entraînement XGBoost...")
    xgb = XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, random_state=42,
        eval_metric='auc', verbosity=0, n_jobs=-1
    )
    xgb.fit(X_tr, y_train, eval_set=[(X_te, y_test)], verbose=False)
    auc_xgb = roc_auc_score(y_test, xgb.predict_proba(X_te)[:, 1])
    print(f"  AUC XGBoost: {auc_xgb:.4f}")

    print("  Entraînement Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_te)[:, 1])
    print(f"  AUC Random Forest: {auc_rf:.4f}")

    ens_proba = 0.55 * xgb.predict_proba(X_te)[:, 1] + 0.45 * rf.predict_proba(X_te)[:, 1]
    auc_ens = roc_auc_score(y_test, ens_proba)
    print(f"  AUC Ensemble: {auc_ens:.4f}")

    joblib.dump(xgb,       f'{MODELS_DIR}/xgb_mortality.pkl')
    joblib.dump(rf,        f'{MODELS_DIR}/rf_mortality.pkl')
    joblib.dump(scaler,    f'{MODELS_DIR}/scaler.pkl')
    joblib.dump(imputer,   f'{MODELS_DIR}/imputer.pkl')
    joblib.dump(available, f'{MODELS_DIR}/features.pkl')
    print(f"  Modeles mortalite sauvegardes (AUC ensemble={auc_ens:.4f})")
    return auc_ens


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TRIAGE — Risk Level + Department
# ═══════════════════════════════════════════════════════════════════════════════
def train_triage():
    print("\n" + "="*60)
    print("2. TRIAGE — Risk Level + Departement")
    print("="*60)

    if not os.path.exists(TRIAGE_PATH):
        print(f"  WARN: {TRIAGE_PATH} non trouve → skip")
        return

    df = pd.read_csv(TRIAGE_PATH, low_memory=False)
    print(f"  {len(df):,} patients charges")
    print(f"  Distribution Risk_Level:\n{df['Risk_Level'].value_counts().to_string()}")

    # ── Features numériques ──
    num_features = ['Age', 'Systolic_BP', 'Heart_Rate', 'Body_Temperature_C',
                    'Respiratory_Rate', 'SpO2']
    available_num = [f for f in num_features if f in df.columns]

    # ── Features texte (Chief_Complaint encodé) ──
    text_features = []
    if 'Chief_Complaint' in df.columns:
        le_cc = LabelEncoder()
        df['chief_complaint_enc'] = le_cc.fit_transform(
            df['Chief_Complaint'].fillna('unknown').str.lower())
        text_features.append('chief_complaint_enc')
        joblib.dump(le_cc, f'{MODELS_DIR}/triage_le_cc.pkl')

    if 'Gender' in df.columns:
        df['gender_enc'] = (df['Gender'].str.upper() == 'M').astype(int)
        text_features.append('gender_enc')

    all_features = available_num + text_features
    print(f"  Features utilisees: {all_features}")

    df_clean = df[all_features + ['Risk_Level']].dropna(subset=['Risk_Level'])
    X = df_clean[all_features].fillna(df_clean[all_features].median(numeric_only=True))

    le_risk = LabelEncoder()
    y = le_risk.fit_transform(df_clean['Risk_Level'].astype(str))
    print(f"  Classes Risk_Level: {list(le_risk.classes_)}")
    print(f"  Echantillons: {len(df_clean)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler_t = StandardScaler()
    X_tr = scaler_t.fit_transform(X_train)
    X_te = scaler_t.transform(X_test)

    print("  Entraînement Gradient Boosting (triage)...")
    gb = GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    gb.fit(X_tr, y_train)
    acc = accuracy_score(y_test, gb.predict(X_te))
    print(f"  Accuracy Triage: {acc:.4f}")
    print(classification_report(y_test, gb.predict(X_te),
                                 target_names=le_risk.classes_, zero_division=0))

    # Modèle département
    if 'Department' in df.columns:
        df_dept = df[all_features + ['Department']].dropna(subset=['Department'])
        X_dept = df_dept[all_features].fillna(df_dept[all_features].median(numeric_only=True))
        le_dept = LabelEncoder()
        y_dept = le_dept.fit_transform(df_dept['Department'].astype(str))
        print(f"  Classes Department: {list(le_dept.classes_)}")

        X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(
            X_dept, y_dept, test_size=0.2, random_state=42, stratify=y_dept)
        X_tr_d_sc = scaler_t.transform(X_tr_d)
        X_te_d_sc = scaler_t.transform(X_te_d)

        gb_dept = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
        gb_dept.fit(X_tr_d_sc, y_tr_d)
        acc_d = accuracy_score(y_te_d, gb_dept.predict(X_te_d_sc))
        print(f"  Accuracy Département: {acc_d:.4f}")

        joblib.dump(gb_dept, f'{MODELS_DIR}/triage_dept_model.pkl')
        joblib.dump(le_dept, f'{MODELS_DIR}/triage_le_dept.pkl')
        print("  Modèle département sauvegardé")

    joblib.dump(gb,           f'{MODELS_DIR}/triage_model.pkl')
    joblib.dump(scaler_t,     f'{MODELS_DIR}/triage_scaler.pkl')
    joblib.dump(le_risk,      f'{MODELS_DIR}/triage_le.pkl')
    joblib.dump(all_features, f'{MODELS_DIR}/triage_features.pkl')
    print(f"  Modèle triage sauvegardé (Accuracy={acc:.4f})")
    return acc


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ICU RISQUES TEMPS RÉEL — Choc septique, Insuff. resp., Instabilité hémo.
# ═══════════════════════════════════════════════════════════════════════════════
def train_icu_risks():
    print("\n" + "="*60)
    print("3. ICU RISQUES TEMPS RÉEL — Dataset Hospital A")
    print("="*60)

    if not os.path.exists(ICU_PATH):
        print(f"  WARN: {ICU_PATH} non trouvé → skip")
        return

    df = pd.read_csv(ICU_PATH, low_memory=False)
    print(f"  {len(df):,} enregistrements chargés")

    INPUT_FEATURES = ['heart_rate', 'spo2', 'resp_rate', 'temperature', 'map']
    TARGETS = ['risk_septic_shock', 'risk_resp_failure', 'risk_hemo_instability']

    available_in  = [f for f in INPUT_FEATURES if f in df.columns]
    available_out = [t for t in TARGETS if t in df.columns]

    if len(available_in) < 3 or len(available_out) == 0:
        print("  WARN: colonnes insuffisantes → skip")
        return

    print(f"  Inputs: {available_in}")
    print(f"  Targets: {available_out}")

    df_clean = df[available_in + available_out].dropna()
    X = df_clean[available_in].values

    scaler_icu = StandardScaler()
    X_sc = scaler_icu.fit_transform(X)

    icu_models = {}
    for target in available_out:
        y = df_clean[target].astype(int).values
        pos_rate = y.mean()
        print(f"\n  [{target}] positifs: {y.sum():,} ({pos_rate*100:.1f}%)")

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y, test_size=0.2, stratify=y, random_state=42)

        scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, scale_pos_weight=scale_pos,
            random_state=42, verbosity=0, n_jobs=-1
        )
        xgb.fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1])
        print(f"  AUC {target}: {auc:.4f}")
        icu_models[target] = xgb

    for target, model in icu_models.items():
        fname = target.replace('risk_', '')
        joblib.dump(model, f'{MODELS_DIR}/icu_{fname}_model.pkl')

    joblib.dump(scaler_icu,   f'{MODELS_DIR}/icu_scaler.pkl')
    joblib.dump(available_in, f'{MODELS_DIR}/icu_features.pkl')
    print(f"\n  {len(icu_models)} modèles ICU risque sauvegardés")
    return icu_models


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("REA-AI — PIPELINE D'ENTRAINEMENT COMPLET")
    print(f"Datasets: {BASE}")
    print(f"Modèles:  {os.path.abspath(MODELS_DIR)}")

    auc_mort  = train_mortality()
    acc_triage = train_triage()
    train_icu_risks()

    print("\n" + "="*60)
    print("ENTRAINEMENT TERMINE")
    if auc_mort:
        print(f"  Mortalité ICU AUC    : {auc_mort:.4f}")
    if acc_triage:
        print(f"  Triage Accuracy      : {acc_triage:.4f}")
    print(f"  Modèles dans         : {os.path.abspath(MODELS_DIR)}")
    print("="*60)
    print("Lancer le service: python api.py")
