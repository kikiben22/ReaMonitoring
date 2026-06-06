# TEST RAPIDE -- verifie que tous les modeles se chargent
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

print("=== TEST DETECTION ===")

# Test imports
try:
    import torch
    print(f"[OK] PyTorch {torch.__version__}")
except Exception as e:
    print(f"[ERR] PyTorch : {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"[OK] NumPy {np.__version__}")
except Exception as e:
    print(f"[ERR] NumPy : {e}")

try:
    from PIL import Image
    print(f"[OK] Pillow OK")
except Exception as e:
    print(f"[ERR] Pillow : {e}")

try:
    import cv2
    print(f"[OK] OpenCV {cv2.__version__}")
except Exception as e:
    print(f"[WARN] OpenCV absent : {e}")

try:
    import mediapipe
    print(f"[OK] MediaPipe {mediapipe.__version__}")
except Exception as e:
    print(f"[WARN] MediaPipe absent : {e}")

print("\n=== CHARGEMENT MODELES ===")

BASE = os.path.dirname(__file__)
ML   = os.path.join(BASE, "..", "ml-service", "models")

models_check = [
    ("eye_model.pth",    os.path.join(ML, "eye_model.pth")),
    ("head_model.pth",   os.path.join(ML, "head_model.pth")),
    ("finger_model.pth", os.path.join(ML, "finger_model.pth")),
    ("body_model.pth",   os.path.join(ML, "body_model.pth")),
    ("nose_model.pth",   os.path.join(ML, "nose_model.pth")),
]

for name, path in models_check:
    if os.path.exists(path):
        try:
            ckpt = torch.load(path, map_location="cpu")
            classes = ckpt.get("classes", ckpt.get("type", "?"))
            acc = ckpt.get("val_acc", 0)
            print(f"[OK] {name:20s} classes={classes}  acc={acc:.1f}%")
        except Exception as e:
            print(f"[ERR] {name}: {e}")
    else:
        print(f"[MANQUANT] {name} -> {path}")

print("\n=== TEST IMAGE FACTICE ===")
try:
    from detect import load_eye_model, load_finger_model, load_body_model, load_nose_model
    from detect import detect_eye, detect_finger, detect_body, detect_nose
    from PIL import Image
    import numpy as np

    img = Image.fromarray(np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8))

    load_eye_model();    r = detect_eye(img);    print(f"[OK] eye    -> {r.get('state', r.get('label','?'))} ({r['confidence']}%)")
    load_finger_model(); r = detect_finger(img); print(f"[OK] finger -> {r['label']} ({r['confidence']}%)")
    load_body_model();   r = detect_body(img);   print(f"[OK] corps  -> {r['label']} ({r['confidence']}%)")
    load_nose_model();   r = detect_nose(img);   print(f"[OK] nose   -> {r['label']} ({r['confidence']}%)")
except Exception as e:
    print(f"[ERR] Test detection: {e}")

print("\n=== TEST ESP32 ===")
try:
    import urllib.request
    url = "http://192.168.100.141/capture"
    req = urllib.request.urlopen(url, timeout=5)
    data = req.read()
    print(f"[OK] ESP32 repond -> {len(data)} bytes")
except Exception as e:
    print(f"[ERR] ESP32 192.168.100.141 : {e}")

print("\nTermine.")
