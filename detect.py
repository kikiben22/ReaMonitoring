"""
DETECT.PY — Service de détection ICU (stdin/stdout JSON)
Intégration avec icuCamera.js via spawn()
Modèles : eye_model.pth (PyTorch MobileNetV2)
"""

import sys, os, json, base64, io, time
import numpy as np

# ── Imports optionnels ────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    import torchvision.models as models
    from PIL import Image
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

# ── Chemins modèles ───────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
EYE_MODEL  = os.path.join(BASE_DIR, "models", "eye_model.pth")
HEAD_MODEL = os.path.join(BASE_DIR, "models", "head_model.pth")

# ── Chargement modèle oeil ────────────────────────────────────────────────────
eye_model    = None
eye_transform = None
eye_classes  = ["closed", "open"]
EYE_IMG_SIZE = 64

def load_eye_model():
    global eye_model, eye_transform, eye_classes, EYE_IMG_SIZE
    if not TORCH_OK:
        return False
    if not os.path.exists(EYE_MODEL):
        _log(f"eye_model.pth introuvable — utilisez train_eye.py pour l'entraîner")
        return False
    try:
        ckpt = torch.load(EYE_MODEL, map_location="cpu")
        EYE_IMG_SIZE = ckpt.get("img_size", 64)
        eye_classes  = ckpt.get("classes", ["closed", "open"])

        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        eye_model = model

        eye_transform = T.Compose([
            T.Resize((EYE_IMG_SIZE, EYE_IMG_SIZE)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _log(f"eye_model chargé → classes={eye_classes}  val_acc={ckpt.get('val_acc', '?'):.1f}%")
        return True
    except Exception as e:
        _log(f"Erreur chargement eye_model: {e}")
        return False

# ── Fonctions utilitaires ─────────────────────────────────────────────────────
def _log(msg):
    print(f"[DETECT] {msg}", file=sys.stderr, flush=True)

def decode_image(b64_str):
    """Décoder base64 → PIL Image RGB"""
    try:
        # Retirer le préfixe data:image/...;base64,
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img
    except Exception as e:
        _log(f"decode_image error: {e}")
        return None

# ── Détection état des yeux ───────────────────────────────────────────────────
def detect_eye(img_pil):
    """Retourne dict {state, confidence, model}"""
    if eye_model is None or img_pil is None:
        return _eye_rules(img_pil)

    try:
        tensor = eye_transform(img_pil).unsqueeze(0)
        with torch.no_grad():
            logits = eye_model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
        closed_p = float(probs[eye_classes.index("closed")] if "closed" in eye_classes else probs[0])
        open_p   = float(probs[eye_classes.index("open")]   if "open"   in eye_classes else probs[1])

        state      = "open"   if open_p > closed_p else "closed"
        confidence = max(open_p, closed_p)

        return {
            "state":      state,
            "open":       round(open_p * 100, 1),
            "closed":     round(closed_p * 100, 1),
            "confidence": round(confidence * 100, 1),
            "model":      "MobileNetV2-eye",
        }
    except Exception as e:
        _log(f"detect_eye error: {e}")
        return _eye_rules(img_pil)

def _eye_rules(img_pil):
    """Détection règles simples (fallback sans modèle)"""
    if img_pil is None:
        return {"state": "unknown", "confidence": 0, "model": "rules"}
    try:
        arr = np.array(img_pil.convert("L"))
        h, w = arr.shape
        center = arr[h//4: 3*h//4, w//4: 3*w//4]
        mean_bright = center.mean()
        # Yeux fermés = zone sombre (paupière)
        state = "open" if mean_bright > 100 else "closed"
        conf  = min(abs(mean_bright - 128) / 128 * 100, 95)
        return {"state": state, "confidence": round(conf, 1), "model": "brightness-rules"}
    except:
        return {"state": "unknown", "confidence": 0, "model": "rules"}

# ── Modèle tête ───────────────────────────────────────────────────────────────
head_model     = None
head_transform = None
head_classes   = ["tete_immobile", "tete_bouge"]
HEAD_IMG_SIZE  = 112

def load_head_model():
    global head_model, head_transform, head_classes, HEAD_IMG_SIZE
    if not TORCH_OK:
        return False
    if not os.path.exists(HEAD_MODEL):
        _log("head_model.pth introuvable — utilisez train_head_model.py")
        return False
    try:
        ckpt = torch.load(HEAD_MODEL, map_location="cpu")
        HEAD_IMG_SIZE = ckpt.get("img_size", 112)
        head_classes  = ckpt.get("classes", ["tete_immobile", "tete_bouge"])

        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.last_channel, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, len(head_classes)),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        head_model = model

        head_transform = T.Compose([
            T.Resize((HEAD_IMG_SIZE, HEAD_IMG_SIZE)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _log(f"head_model chargé → classes={head_classes}  val_acc={ckpt.get('val_acc', 0):.1f}%")
        return True
    except Exception as e:
        _log(f"Erreur chargement head_model: {e}")
        return False

def detect_head(img_pil):
    """Retourne dict {state, confidence, model}"""
    if head_model is None or img_pil is None:
        return {"state": "tete_immobile", "confidence": 0, "model": "none"}
    try:
        tensor = head_transform(img_pil).unsqueeze(0)
        with torch.no_grad():
            logits = head_model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
        idx        = int(probs.argmax())
        state      = head_classes[idx]
        confidence = float(probs[idx]) * 100
        return {
            "state":      state,
            "confidence": round(confidence, 1),
            "model":      "MobileNetV2-head",
            "probs":      {c: round(float(probs[i]) * 100, 1) for i, c in enumerate(head_classes)},
        }
    except Exception as e:
        _log(f"detect_head error: {e}")
        return {"state": "tete_immobile", "confidence": 0, "model": "error"}

# ── Détection mouvement (frame differencing côté Python) ──────────────────────
prev_frame = None
def detect_movement(img_pil):
    global prev_frame
    if img_pil is None:
        return {"movement": "STABLE", "score": 0}
    try:
        small = img_pil.resize((64, 48)).convert("L")
        arr   = np.array(small, dtype=np.float32)
        if prev_frame is None:
            prev_frame = arr
            return {"movement": "STABLE", "score": 0}
        diff  = np.abs(arr - prev_frame).mean()
        prev_frame = arr
        if diff > 20:   mv = "AGITATION"
        elif diff > 8:  mv = "MOUVEMENT"
        else:           mv = "STABLE"
        return {"movement": mv, "score": round(float(diff), 2)}
    except:
        return {"movement": "STABLE", "score": 0}

# ── Traitement d'un message JSON ─────────────────────────────────────────────
def process(msg):
    img_b64 = msg.get("image", "")
    tasks   = msg.get("tasks", ["eye", "movement"])
    req_id  = msg.get("id", "")

    img_pil = decode_image(img_b64) if img_b64 else None
    result  = {"id": req_id, "timestamp": time.time()}

    if "eye" in tasks:
        result["eye"] = detect_eye(img_pil)

    if "head" in tasks:
        result["head"] = detect_head(img_pil)

    if "movement" in tasks:
        result["movement"] = detect_movement(img_pil)

    # Champs compatibles avec le schéma MongoDB de icuCamera.js
    result["eye_state"]  = result.get("eye", {}).get("state", "unknown")
    result["eye_conf"]   = result.get("eye", {}).get("confidence", 0)
    result["tete"]       = result.get("head", {}).get("state", "tete_immobile")
    result["tete_conf"]  = result.get("head", {}).get("confidence", 0)
    result["mouvement"]  = result.get("movement", {}).get("movement", "STABLE")

    return result

# ── Main — boucle stdin/stdout ────────────────────────────────────────────────
def main():
    _log("Démarrage detect.py")
    _log(f"PyTorch disponible: {TORCH_OK}")

    # Charger modèles
    eye_ok  = load_eye_model()
    head_ok = load_head_model()
    _log(f"eye_model : {'✅' if eye_ok  else '❌ (lancer train_eye.py)'}")
    _log(f"head_model: {'✅' if head_ok else '❌ (lancer train_head_model.py)'}")

    # Signal de disponibilité pour icuCamera.js
    print(json.dumps({"status": "ready", "eye_model": eye_ok, "head_model": head_ok}), flush=True)

    # Boucle principale
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg    = json.loads(line)
            result = process(msg)
            print(json.dumps(result), flush=True)
        except json.JSONDecodeError as e:
            _log(f"JSON parse error: {e}")
            print(json.dumps({"error": str(e)}), flush=True)
        except Exception as e:
            _log(f"process error: {e}")
            print(json.dumps({"error": str(e)}), flush=True)

if __name__ == "__main__":
    main()
