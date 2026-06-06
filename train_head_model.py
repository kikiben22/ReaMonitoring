# HEAD DIRECTION MODEL -- REA Monitor
# Approche : angles Pan/Tilt du CSV -> classes GAUCHE/DROITE/HAUT/BAS/CENTRE
# Pas besoin d'images : MediaPipe estime les angles depuis la camera en temps reel
# Ce script calibre les seuils depuis le CSV kara2018
# Sortie : ml-service/models/head_model.pth (seuils + metadata)

import os, csv, json, torch
import numpy as np

CSV_PATH   = r"C:\Users\DELL\Desktop\detection\data\head\kara2018_headposeannotations\headpose_groundtruth.csv"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUT_MODEL  = os.path.join(MODELS_DIR, "head_model.pth")

os.makedirs(MODELS_DIR, exist_ok=True)

def log(msg): print(f"[HEAD] {msg}", flush=True)

# Seuils de classification direction
# Pan  < -PAN_THR  -> GAUCHE
# Pan  >  PAN_THR  -> DROITE
# Tilt < -TILT_THR -> HAUT
# Tilt >  TILT_THR -> BAS
# Sinon            -> CENTRE
PAN_THR  = 20   # degres
TILT_THR = 15   # degres

def angle_to_class(tilt, pan):
    if pan < -PAN_THR:   return "GAUCHE"
    if pan >  PAN_THR:   return "DROITE"
    if tilt < -TILT_THR: return "HAUT"
    if tilt >  TILT_THR: return "BAS"
    return "CENTRE"

def main():
    log(f"Lecture CSV : {CSV_PATH}")

    if not os.path.exists(CSV_PATH):
        log(f"ERREUR : CSV introuvable -> {CSV_PATH}")
        return

    tilts, pans, classes_list = [], [], []
    with open(CSV_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            try:
                t = float(row["Tilt"])
                p = float(row["Pan"])
                tilts.append(t)
                pans.append(p)
                classes_list.append(angle_to_class(t, p))
            except (ValueError, KeyError):
                continue

    tilts = np.array(tilts)
    pans  = np.array(pans)

    log(f"Total echantillons : {len(tilts)}")
    log(f"Tilt : min={tilts.min():.0f}  max={tilts.max():.0f}  moy={tilts.mean():.1f}")
    log(f"Pan  : min={pans.min():.0f}  max={pans.max():.0f}  moy={pans.mean():.1f}")

    from collections import Counter
    dist = Counter(classes_list)
    log(f"\nDistribution des classes :")
    for cls in ["GAUCHE", "DROITE", "HAUT", "BAS", "CENTRE"]:
        n = dist.get(cls, 0)
        bar = "#" * (n // 2)
        log(f"  {cls:8s} : {n:4d}  {bar}")

    # Sauvegarder les seuils comme "modele"
    model_data = {
        "type":       "head_pose_thresholds",
        "classes":    ["GAUCHE", "DROITE", "HAUT", "BAS", "CENTRE"],
        "pan_thr":    PAN_THR,
        "tilt_thr":   TILT_THR,
        "pan_mean":   float(pans.mean()),
        "tilt_mean":  float(tilts.mean()),
        "pan_std":    float(pans.std()),
        "tilt_std":   float(tilts.std()),
        "n_samples":  len(tilts),
        "distribution": dict(dist),
    }

    torch.save(model_data, OUT_MODEL)
    log(f"\nModele sauvegarde -> {OUT_MODEL}")
    log(f"Seuils : Pan>|{PAN_THR}| -> GAUCHE/DROITE  |  Tilt>|{TILT_THR}| -> HAUT/BAS")
    log(f"\nPour utiliser : redemarrez le backend Node.js")
    log(f"detect.py utilisera MediaPipe pour estimer Pan/Tilt depuis la camera")
    log(f"puis classifiera avec ces seuils en temps reel.")

if __name__ == "__main__":
    main()
