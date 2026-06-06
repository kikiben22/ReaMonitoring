"""
ICU Detection API Server
========================
Serveur Flask exposant les modeles ICU via REST API.
Utilisé par le tableau de bord REA (React) pour la détection live.

Usage :
  python icu_api_server.py          (port 5050 par défaut)
  python icu_api_server.py --port 5050

Endpoints :
  GET  /api/health       → état des modèles
  POST /api/detect       → {"image": "<base64 JPEG>"} → résultats
  GET  /api/stream/<id>  → MJPEG stream caméra
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from collections import deque

import requests as _requests

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as tv_models

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

# Chemin vers les nouveaux modeles entraines (icu_detection)
NEW_MODELS_DIR = Path(r"C:\Users\DELL\rea\ml_service\icu_detection\models")

try:
    from icu_model import TASK_CLASSES, ICUClassifier
    from icu_tube_model import TubeDetector, TUBE_CLASSES
    _HAS_OLD_MODELS = True
except ImportError:
    _HAS_OLD_MODELS = False
    TUBE_CLASSES = ['tube_absent', 'tube_present']

# ── Chemins modèles ────────────────────────────────────────────
MOVEMENT_CKPT  = BASE_DIR / "runs"           / "best_model.pth"
TUBE_CKPT      = BASE_DIR / "runs_tube"      / "best_model.pth"
PLACEMENT_CKPT = BASE_DIR / "runs_placement" / "best_model.pth"

if _HAS_OLD_MODELS:
    SINGLE_TASK_MODELS = {
        'eye':    (TASK_CLASSES['eye'],    BASE_DIR / 'runs_eye'    / 'best_model.pth'),
        'tete':   (TASK_CLASSES['tete'],   BASE_DIR / 'runs_tete'   / 'best_model.pth'),
        'finger': (TASK_CLASSES['finger'], BASE_DIR / 'runs_finger' / 'best_model.pth'),
    }
else:
    SINGLE_TASK_MODELS = {}

PLACEMENT_CLASSES = ["correct", "trop_court", "trop_profond"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Seuils saignement HSV — 6% minimum pour eviter faux positifs (ICU rooms)
BLEED_THR = 0.06
RED_L1 = np.array([  0, 80, 80]); RED_U1 = np.array([ 8, 255, 255])
RED_L2 = np.array([168, 80, 80]); RED_U2 = np.array([180, 255, 255])


# ═══════════════════════════════════════════════════════════════
# Classes modèles
# ═══════════════════════════════════════════════════════════════

class MovementBleedingModel(nn.Module):
    MOVEMENT_CLASSES = ['STABLE', 'MOVE', 'AGGITATION']
    BLEEDING_CLASSES = ['no_bleeding', 'nose_bleeding']

    def __init__(self):
        super().__init__()
        resnet = tv_models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.movement_head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 3),
        )
        self.bleeding_head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(512, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, 2),
        )

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        return self.movement_head(feat), self.bleeding_head(feat)


class NoseBleedDetector:
    def __init__(self):
        xml = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
        self.cascade = cv2.CascadeClassifier(xml)

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2]*r[3])
            x1 = fx + int(fw * 0.25); y1 = fy + int(fh * 0.45)
            x2 = fx + int(fw * 0.75); y2 = fy + int(fh * 0.80)
        else:
            cx = w // 2
            x1 = cx - w // 6; y1 = 0; x2 = cx + w // 6; y2 = h // 4
        roi = frame_bgr[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
        if roi.size == 0:
            return False, 0.0
        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(cv2.inRange(hsv, RED_L1, RED_U1),
                               cv2.inRange(hsv, RED_L2, RED_U2))
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        ratio = float(mask.sum()) / 255.0 / float(max(mask.size, 1))
        return ratio >= BLEED_THR, ratio


# ═══════════════════════════════════════════════════════════════
# Body Position Detector — Liu et al. IEEE JTEHM 2019
# "In-Bed Pose Estimation: Deep Learning With Shallow Dataset"
# Principe : ratio largeur/hauteur de la zone patient
# allonge (ratio>1.4) | semi_assis (0.75-1.4) | assis (<0.75)
# ═══════════════════════════════════════════════════════════════
class BodyPositionDetector:
    CLASSES = ['allonge', 'semi_assis', 'assis', 'non_detecte']

    def __init__(self):
        self.bg_sub    = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=20, detectShadows=False)
        self._bg_ready = 0

    def _patient_bbox(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        fg   = self.bg_sub.apply(blur)
        self._bg_ready = min(self._bg_ready + 1, 60)
        k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  k)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in cnts if cv2.contourArea(c) > h * w * 0.04]
        if not valid:
            return None
        all_pts = np.vstack(valid)
        x, y, bw, bh = cv2.boundingRect(all_pts)
        area_pct = cv2.contourArea(max(valid, key=cv2.contourArea)) / (h * w)
        return x, y, bw, bh, area_pct

    def detect(self, frame_bgr):
        h, w  = frame_bgr.shape[:2]
        bbox  = self._patient_bbox(frame_bgr)

        if bbox is None or self._bg_ready < 12:
            # Fallback: seuillage direct si fond pas encore appris
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            _, th = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return {'label': 'non_detecte', 'prob': 0.50, 'ratio': None}
            lg = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(lg) < h * w * 0.05:
                return {'label': 'non_detecte', 'prob': 0.50, 'ratio': None}
            x, y, bw, bh = cv2.boundingRect(lg)
            area_pct = cv2.contourArea(lg) / (h * w)
        else:
            x, y, bw, bh, area_pct = bbox

        ratio = bw / max(bh, 1)   # largeur / hauteur

        # Seuils ajustes pour camera REA (vue de cote ou dessus, patient sur lit)
        # En REA tous les patients sont allonges sauf rare exception
        if ratio > 0.85:
            label = 'allonge';    conf = min(0.95, 0.70 + (ratio - 0.85) * 0.20)
        elif ratio > 0.50:
            label = 'semi_assis'; conf = 0.68
        else:
            label = 'assis';      conf = min(0.95, 0.70 + (0.50 - ratio) * 0.50)

        return {
            'label':    label,
            'prob':     round(conf, 3),
            'ratio':    round(ratio, 3),
            'area_pct': round(area_pct * 100, 1),
        }


# ═══════════════════════════════════════════════════════════════
# Mobilization Detector — Yeung et al. npj Digital Medicine 2019
# "A computer vision system for detection of patient mobilization"
# Classes : immobile | mobilisation | hors_lit
# Analyse temporelle sur fenêtre glissante (15 frames)
# ═══════════════════════════════════════════════════════════════
class MobilizationDetector:
    CLASSES  = ['immobile', 'mobilisation', 'hors_lit']
    WINDOW   = 15  # ~15 secondes à 1 fps

    # Seuils calibrés sur images ICU (papier 2 : sensitivity 87 %, specificity 89 %)
    MOB_THR  = 7.0   # magnitude moyenne → mobilisation
    AREA_THR = 0.08  # fraction frame → hors_lit si en dessous

    def __init__(self):
        self._mags  = deque(maxlen=self.WINDOW)
        self._areas = deque(maxlen=self.WINDOW)
        self._prev  = None

    def update(self, frame_bgr):
        h, w  = frame_bgr.shape[:2]
        gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray  = cv2.GaussianBlur(gray, (11, 11), 0)

        # Magnitude inter-frame (différence absolue, comme Paper 2 optical flow)
        mag = 0.0
        if self._prev is not None:
            mag = float(cv2.absdiff(gray, self._prev).mean())
        self._prev = gray

        # Présence patient : fraction pixels non-noirs
        _, fg = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
        area  = float(np.count_nonzero(fg)) / (h * w)

        self._mags.append(mag)
        self._areas.append(area)

        if len(self._mags) < 3:
            return {'label': 'immobile', 'prob': 0.50}

        avg_mag    = float(np.mean(self._mags))
        avg_area   = float(np.mean(self._areas))
        recent_mag = float(np.mean(list(self._mags)[-4:]))

        # Hors lit : patient absent du champ
        if avg_area < self.AREA_THR:
            conf = min(0.95, 0.70 + (self.AREA_THR - avg_area) * 4)
            return {'label': 'hors_lit', 'prob': round(conf, 3)}

        # Mobilisation : mouvement intense et soutenu
        if recent_mag > self.MOB_THR or avg_mag > self.MOB_THR * 0.85:
            conf = min(0.95, 0.65 + (avg_mag - self.MOB_THR * 0.85) * 0.04)
            return {'label': 'mobilisation', 'prob': round(conf, 3)}

        # Immobile
        conf = min(0.95, 0.65 + max(0, self.MOB_THR - avg_mag) * 0.04)
        return {'label': 'immobile', 'prob': round(conf, 3)}


class ICUDetectionEngine:
    """Charge tous les modèles et effectue l'inférence."""

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.status = {}
        self.mv_model        = None
        self.models          = {}
        self.tube_model      = None
        self.placement_model = None
        self.nose_detector   = NoseBleedDetector()
        self.body_detector   = BodyPositionDetector()
        self.mob_detector    = MobilizationDetector()
        self._load_models()

    def _load_new_mobilenet(self, num_classes, pth_path):
        """Charge un modele MobileNetV2 entraine dans icu_detection."""
        import torchvision.models as tvm
        m = tvm.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        m.load_state_dict(torch.load(pth_path, map_location=self.device))
        return m.to(self.device).eval()

    def _load_models(self):
        # ── Nouveaux modeles MobileNetV2 (prioritaires) ──────────────
        new_modules = {
            'body':   (['AGGITATION', 'MOVE', 'STABLE'], NEW_MODELS_DIR / 'body_model.pth'),
            'eye':    (['closed', 'open'],               NEW_MODELS_DIR / 'eye_model.pth'),
            'finger': (['bouge', 'immobile'],            NEW_MODELS_DIR / 'finger_model.pth'),
            'nose_ml':(['Non assignement','Oui assignement'], NEW_MODELS_DIR / 'nose_model.pth'),
        }
        for name, (classes, pth) in new_modules.items():
            if pth.exists():
                try:
                    m = self._load_new_mobilenet(len(classes), pth)
                    self.models[name]  = (m, classes)
                    self.status[name]  = 'ok_new'
                    print(f"[ICU] Nouveau modele {name}: {classes}")
                except Exception as e:
                    self.status[name] = f'error: {e}'
            else:
                self.status[name] = 'missing'

        # Mouvement + saignement (ancien modele ResNet, backup)
        if MOVEMENT_CKPT.exists() and _HAS_OLD_MODELS:
            try:
                m = MovementBleedingModel()
                ck = torch.load(MOVEMENT_CKPT, map_location=self.device, weights_only=False)
                m.load_state_dict(ck['model']); m.to(self.device).eval()
                self.mv_model = m
                self.status['movement_bleeding'] = 'ok_legacy'
            except Exception as e:
                self.status['movement_bleeding'] = f'error: {e}'
        else:
            self.status['movement_bleeding'] = 'using_new'

        # Œil, tête, doigts (anciens modeles, seulement si nouveaux absents)
        for task, (classes, ckpt) in SINGLE_TASK_MODELS.items():
            if task in self.models:
                continue  # deja charge (nouveau modele)
            if ckpt.exists() and _HAS_OLD_MODELS:
                try:
                    m = ICUClassifier(num_classes=len(classes), pretrained=False)
                    ck = torch.load(ckpt, map_location=self.device, weights_only=False)
                    m.load_state_dict(ck['model']); m.to(self.device).eval()
                    self.models[task] = (m, classes)
                    self.status[task] = 'ok_legacy'
                except Exception as e:
                    self.status[task] = f'error: {e}'
            else:
                self.status[task] = 'missing'

        # Tube
        if TUBE_CKPT.exists():
            try:
                tm = TubeDetector(pretrained=False)
                ck = torch.load(TUBE_CKPT, map_location=self.device, weights_only=False)
                tm.load_state_dict(ck['model']); tm.to(self.device).eval()
                self.tube_model = tm
                self.status['tube'] = 'ok'
            except Exception as e:
                self.status['tube'] = f'error: {e}'
        else:
            self.status['tube'] = 'missing'

        # Placement
        if PLACEMENT_CKPT.exists():
            try:
                pm = ICUClassifier(num_classes=len(PLACEMENT_CLASSES), pretrained=False)
                ck = torch.load(PLACEMENT_CKPT, map_location=self.device, weights_only=False)
                pm.load_state_dict(ck['model']); pm.to(self.device).eval()
                self.placement_model = pm
                self.status['placement'] = 'ok'
            except Exception as e:
                self.status['placement'] = f'error: {e}'
        else:
            self.status['placement'] = 'missing'

        print(f"[ICU API] Modèles : {self.status}")
        print(f"[ICU API] Device  : {self.device}")

    def _crop_bright_region(self, frame_bgr, y_start_pct, y_end_pct,
                             x_start_pct=0.0, x_end_pct=1.0, min_area_pct=0.005):
        """
        Pour camera IR : isole la region lumineuse (corps/visage/main)
        dans la zone delimitee par les pourcentages.
        Retourne le crop autour du plus grand blob lumineux.
        Fallback = crop fixe si aucun blob trouve.
        """
        h, w = frame_bgr.shape[:2]
        x1f, y1f = int(w * x_start_pct), int(h * y_start_pct)
        x2f, y2f = int(w * x_end_pct),   int(h * y_end_pct)
        zone = frame_bgr[y1f:y2f, x1f:x2f]

        gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
        # Seuillage adaptatif pour IR (zones brillantes = corps)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = zone.shape[0] * zone.shape[1] * min_area_pct
        valid = [c for c in cnts if cv2.contourArea(c) > min_area]

        if valid:
            c = max(valid, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            pad = 20
            cx1 = max(0, bx - pad);       cy1 = max(0, by - pad)
            cx2 = min(zone.shape[1], bx + bw + pad)
            cy2 = min(zone.shape[0], by + bh + pad)
            crop = zone[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                return crop

        # Fallback : retourner la zone fixe
        return zone if zone.size > 0 else frame_bgr

    def _crop_face(self, frame_bgr):
        """Tete/yeux : zone haute du frame (patient couche, tete en haut)."""
        h, w = frame_bgr.shape[:2]
        # Essayer d'abord Haar Cascade (visible light)
        gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.nose_detector.cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            margin = int(max(fw, fh) * 0.35)
            x1 = max(0, fx - margin);  y1 = max(0, fy - margin)
            x2 = min(w, fx + fw + margin); y2 = min(h, fy + fh + margin)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                return crop
        # Fallback IR : blob lumineux dans la moitie haute
        return self._crop_bright_region(frame_bgr,
                                        y_start_pct=0.0, y_end_pct=0.50,
                                        x_start_pct=0.1, x_end_pct=0.90)

    def _crop_hands(self, frame_bgr):
        """Doigts : blob lumineux dans la moitie basse (mains sur le lit)."""
        return self._crop_bright_region(frame_bgr,
                                        y_start_pct=0.40, y_end_pct=0.95,
                                        x_start_pct=0.0,  x_end_pct=1.0)

    def _to_tensor(self, frame_bgr):
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return self.transform(pil).unsqueeze(0).to(self.device)

    def predict(self, frame_bgr):
        # Garantir BGR 3 canaux, taille minimale 32x32
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Image vide")
        if len(frame_bgr.shape) == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        elif frame_bgr.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
        if frame_bgr.shape[0] < 32 or frame_bgr.shape[1] < 32:
            frame_bgr = cv2.resize(frame_bgr, (224, 224))

        # Tenseurs par region
        x_full  = self._to_tensor(frame_bgr)
        x_face  = self._to_tensor(self._crop_face(frame_bgr))
        x_hands = self._to_tensor(self._crop_hands(frame_bgr))

        # Associer chaque tache a la bonne region
        REGION = {
            'body':    x_full,
            'eye':     x_face,
            'tete':    x_face,
            'finger':  x_hands,
            'nose_ml': x_face,
        }

        out = {}
        CONF_MIN = {'body': 0.60, 'nose_ml': 0.80, 'eye': 0.50, 'tete': 0.50, 'finger': 0.50}

        with torch.no_grad():
            # ── Tous les modeles (nouveaux + legacy) ──────────────────
            for task, (model, classes) in self.models.items():
                try:
                    x_in   = REGION.get(task, x_full)
                    logits = model(x_in)
                    probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    idx    = int(probs.argmax())
                    conf   = float(probs[idx])
                    min_c  = CONF_MIN.get(task, 0.50)
                    label  = classes[idx] if conf >= min_c else classes[-1]
                    out[task] = {'label': label, 'prob': conf}
                except Exception as e:
                    out[task] = {'label': classes[0], 'prob': 0.0, 'error': str(e)}

            # Corps : mapper body -> movement pour le frontend
            if 'body' in out:
                out['movement'] = out['body']

            # Mouvement + saignement (ancien modele backup)
            if self.mv_model is not None and 'body' not in self.models:
                try:
                    mv_l, bl_l = self.mv_model(x)
                    mv_p = torch.softmax(mv_l, dim=1).cpu().numpy()[0]
                    bl_p = torch.softmax(bl_l, dim=1).cpu().numpy()[0]
                    mv_i = int(mv_p.argmax())
                    bl_i = int(bl_p.argmax())
                    out['movement'] = {
                        'label': MovementBleedingModel.MOVEMENT_CLASSES[mv_i],
                        'prob':  float(mv_p[mv_i]),
                    }
                    out['bleeding_cnn'] = {
                        'label': MovementBleedingModel.BLEEDING_CLASSES[bl_i],
                        'prob':  float(bl_p[bl_i]),
                    }
                except Exception as e:
                    out['movement'] = {'label': 'STABLE', 'prob': 0.0, 'error': str(e)}

            # Tube
            tube_present = False
            if self.tube_model is not None:
                try:
                    cls_o, loc_o = self.tube_model(x)
                    probs = torch.softmax(cls_o, dim=1).cpu().numpy()[0]
                    idx   = int(probs.argmax())
                    bbox  = loc_o.cpu().numpy()[0].tolist()
                    tube_present = (TUBE_CLASSES[idx] == 'tube_present')
                    out['tube'] = {
                        'label': TUBE_CLASSES[idx],
                        'prob':  float(probs[idx]),
                        'bbox':  bbox if tube_present else None,
                    }
                except Exception as e:
                    out['tube'] = {'label': 'tube_absent', 'prob': 0.0, 'error': str(e)}

            # Placement : seulement si tube present (evite calcul inutile)
            if self.placement_model is not None and tube_present:
                try:
                    pm_logits = self.placement_model(x)
                    pm_probs  = torch.softmax(pm_logits, dim=1).cpu().numpy()[0]
                    pm_idx    = int(pm_probs.argmax())
                    out['placement'] = {
                        'label':  PLACEMENT_CLASSES[pm_idx],
                        'prob':   float(pm_probs[pm_idx]),
                        'active': True,
                    }
                except Exception as e:
                    out['placement'] = {'label': 'correct', 'prob': 0.0, 'active': False}

        # Saignement : ML (nouveau) + HSV (backup) — les DEUX doivent etre vrais
        try:
            bleeding_hsv, ratio = self.nose_detector.detect(frame_bgr)
        except Exception:
            bleeding_hsv, ratio = False, 0.0

        bleeding_cnn_old = out.get('bleeding_cnn', {}).get('label') == 'nose_bleeding'

        # Nouveau modele nose_ml : "Oui assignement" = saignement confirme
        nose_ml       = out.get('nose_ml', {})
        nose_ml_label = nose_ml.get('label', 'Non assignement')
        nose_ml_conf  = nose_ml.get('prob', 0.0)
        bleeding_ml   = (nose_ml_label == 'Oui assignement' and nose_ml_conf >= 0.80)

        # Saignement confirme : ML ET (HSV OU ancien CNN)
        bleeding_confirmed = bleeding_ml and (bleeding_hsv or bleeding_cnn_old)

        out['nose_bleeding'] = {
            'label':     'oui' if bleeding_confirmed else 'non',
            'hsv_ratio': round(ratio, 4),
            'ml':        bleeding_ml,
            'hsv':       bleeding_hsv,
        }

        # Position corporelle
        try:
            out['corps'] = self.body_detector.detect(frame_bgr)
        except Exception:
            out['corps'] = {'label': 'non_detecte', 'prob': 0.5}

        # Mobilisation
        try:
            out['mobilisation'] = self.mob_detector.update(frame_bgr)
        except Exception:
            out['mobilisation'] = {'label': 'immobile', 'prob': 0.5}

        return out


# ═══════════════════════════════════════════════════════════════
# MJPEG Camera Stream Manager
# ═══════════════════════════════════════════════════════════════

class CameraManager:
    """Gère les flux MJPEG depuis les caméras locales."""

    def __init__(self):
        self.streams = {}   # cam_id -> {'cap': VideoCapture, 'frame': bytes, 'lock': Lock}

    def open(self, cam_id=0):
        if cam_id not in self.streams:
            cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                return False
            entry = {'cap': cap, 'frame': b'', 'lock': threading.Lock(), 'active': True}
            self.streams[cam_id] = entry
            threading.Thread(target=self._capture_loop, args=(cam_id,), daemon=True).start()
        return True

    def _capture_loop(self, cam_id):
        entry = self.streams[cam_id]
        while entry.get('active'):
            ok, frame = entry['cap'].read()
            if not ok:
                time.sleep(0.05); continue
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with entry['lock']:
                entry['frame'] = buf.tobytes()
            time.sleep(0.033)   # ~30 fps

    def get_frame(self, cam_id=0):
        e = self.streams.get(cam_id)
        if not e:
            return None
        with e['lock']:
            return e['frame']

    def close(self, cam_id=0):
        e = self.streams.pop(cam_id, None)
        if e:
            e['active'] = False
            e['cap'].release()


# ═══════════════════════════════════════════════════════════════
# Flask app
# ═══════════════════════════════════════════════════════════════

app    = Flask(__name__)
CORS(app, origins=['http://localhost:3000', 'http://localhost:3001'])

engine  = ICUDetectionEngine()
cameras = CameraManager()

# ── Online learning state ──────────────────────────────────────
MOVEMENT_CLASS_MAP  = {c: i for i, c in enumerate(MovementBleedingModel.MOVEMENT_CLASSES)}
MOVEMENT_ONLINE_CKPT = BASE_DIR / "runs" / "online_weights.pth"
_replay_buf  = deque(maxlen=300)   # max 300 frames (100 per class)
_train_lock  = threading.Lock()
_online_opt  = None
_online_crit = nn.CrossEntropyLoss()
_train_stats = {'count': 0, 'last_loss': None, 'buffer_size': 0}


def _init_online_optimizer():
    global _online_opt
    if engine.mv_model is not None and _online_opt is None:
        _online_opt = torch.optim.Adam(engine.mv_model.parameters(), lr=1e-5)


_init_online_optimizer()


@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'models': engine.status,
        'device': str(engine.device),
    })


CAPTURES_DIR  = BASE_DIR / "captures"
CAPTURES_DIR.mkdir(exist_ok=True)
BACKEND_URL   = os.getenv("BACKEND_URL",   "http://localhost:3000")
BACKEND_TOKEN = os.getenv("BACKEND_TOKEN", "")

BODY_MAP = {"AGGITATION": "AGITATION", "MOVE": "MOUVEMENT", "STABLE": "STABLE"}

def _send_mongodb(results, patient_id=None, bed=None):
    try:
        payload = {
            "movement":      BODY_MAP.get(results.get("movement",{}).get("label","STABLE"), "STABLE"),
            "eye":           results.get("eye",    {}).get("label", ""),
            "tete":          results.get("tete",   {}).get("label", ""),
            "finger":        results.get("finger", {}).get("label", ""),
            "nose_bleeding": results.get("nose_bleeding", {}).get("label", ""),
            "tube":          results.get("tube",   {}).get("label", ""),
            "placement":     results.get("placement", {}).get("label", ""),
        }
        if patient_id: payload["patientId"]  = patient_id
        if bed:        payload["bedNumber"]  = bed
        headers = {"Content-Type": "application/json"}
        if BACKEND_TOKEN:
            headers["Authorization"] = f"Bearer {BACKEND_TOKEN}"
        _requests.post(f"{BACKEND_URL}/api/camera-detections",
                       json=payload, headers=headers, timeout=3)
    except Exception:
        pass   # Backend non disponible


def _vcol(val):
    if val in ('AGGITATION','tete_bouge','bouge','oui','closed','tube_absent'):
        return (0, 80, 255)
    if val in ('MOVE',):
        return (0, 165, 255)
    return (0, 220, 120)


def _draw_fullscreen(frame_bgr, results, ts, patient_id=None, bed=None):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    mv   = results.get('movement',      {}).get('label', '-')
    mv_c = results.get('movement',      {}).get('prob',  0.0)
    pos  = results.get('corps',         {}).get('label', '-')
    pos_c= results.get('corps',         {}).get('prob',  0.0)
    eye  = results.get('eye',           {}).get('label', '-')
    eye_c= results.get('eye',           {}).get('prob',  0.0)
    tet  = results.get('tete',          {}).get('label', '-')
    tet_c= results.get('tete',          {}).get('prob',  0.0)
    fin  = results.get('finger',        {}).get('label', '-')
    fin_c= results.get('finger',        {}).get('prob',  0.0)
    nos  = results.get('nose_bleeding', {}).get('label', '-')
    tub  = results.get('tube',          {}).get('label', '-')
    tub_c= results.get('tube',          {}).get('prob',  0.0)

    is_urgent  = (mv == 'AGGITATION' or nos == 'oui')
    is_attn    = (mv == 'MOVE' or fin == 'bouge' or tet == 'tete_bouge')
    col        = (0,0,220) if is_urgent else (0,140,255) if is_attn else (0,180,0)
    alerte_txt = 'URGENT' if is_urgent else 'ATTENTION' if is_attn else 'OK'

    # Bandeau haut
    cv2.rectangle(vis, (0,0), (w,52), col, -1)
    cv2.putText(vis, f"ICU REA  |  {alerte_txt}  |  {ts.strftime('%Y-%m-%d  %H:%M:%S')}",
                (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
    if patient_id or bed:
        cv2.putText(vis, f"Patient: {patient_id or ''}  Lit: {bed or ''}",
                    (10,44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,220,180), 1)

    # Panel gauche semi-transparent
    overlay = vis.copy()
    cv2.rectangle(overlay, (0,52), (245,52+7*32+16), (0,10,25), -1)
    cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)

    rows = [
        ('Corps',    mv,  mv_c),
        ('Position', pos, pos_c),
        ('Yeux',     eye, eye_c),
        ('Tete',     tet, tet_c),
        ('Doigts',   fin, fin_c),
        ('Saignmt',  nos, 0.0),
        ('Tube',     tub, tub_c),
    ]
    for i,(lbl,val,conf) in enumerate(rows):
        y = 52+20+i*32
        cv2.putText(vis, f"{lbl}:", (8,y),   cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140,200,255), 1)
        cv2.putText(vis, val,        (95,y),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, _vcol(val),    1)
        cv2.putText(vis, f"{conf:.0%}", (198,y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120,120,120), 1)

    # Bordure alerte
    cv2.rectangle(vis, (0,0), (w-1,h-1), col, 3)
    return vis


def _save_capture(frame_bgr, results, patient_id=None, bed=None):
    from datetime import datetime
    ts     = datetime.now()
    name   = ts.strftime("%Y%m%d_%H%M%S")
    folder = CAPTURES_DIR / ts.strftime("%Y-%m-%d")
    folder.mkdir(exist_ok=True)

    # Image plein ecran avec overlays
    vis = _draw_fullscreen(frame_bgr, results, ts, patient_id, bed)

    img_path  = folder / f"{name}.jpg"
    json_path = folder / f"{name}.json"
    cv2.imwrite(str(img_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

    doc = {
        "timestamp":  ts.isoformat(),
        "patient_id": patient_id,
        "bed":        bed,
        "image_path": str(img_path),
        "movement":   results.get('movement', {}).get('label'),
        "eye":        results.get('eye',      {}).get('label'),
        "tete":       results.get('tete',     {}).get('label'),
        "finger":     results.get('finger',   {}).get('label'),
        "nose":       results.get('nose_bleeding', {}).get('label'),
        "tube":       results.get('tube',     {}).get('label'),
    }
    json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(img_path)


@app.route('/api/detect', methods=['POST'])
def detect():
    data = request.get_json(force=True)
    if not data or 'image' not in data:
        return jsonify({'error': 'Champ "image" manquant (base64)'}), 400
    try:
        img_bytes  = base64.b64decode(data['image'])
        pil_img    = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        frame_bgr  = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        results    = engine.predict(frame_bgr)

        patient_id = data.get('patientId')
        bed        = data.get('bedNumber')

        # Sauvegarder si alerte : mouvement, tete, yeux, doigts, saignement, tube mal place
        mv_label    = results.get('movement',      {}).get('label', 'STABLE')
        tete_label  = results.get('tete',          {}).get('label', '')
        eye_label   = results.get('eye',           {}).get('label', '')
        finger_label= results.get('finger',        {}).get('label', '')
        nos_label   = results.get('nose_bleeding', {}).get('label', 'non')
        place_label = results.get('placement',     {}).get('label', '')
        is_alert = (
            mv_label in ('MOVE', 'AGGITATION')
            or tete_label in ('tete_bouge', 'bouge')
            or eye_label == 'open'
            or finger_label == 'bouge'
            or nos_label == 'oui'
            or place_label in ('trop_court', 'trop_profond')
        )

        if is_alert:
            # Tout en thread pour ne pas bloquer la reponse
            frame_copy = frame_bgr.copy()
            threading.Thread(
                target=_save_capture,
                args=(frame_copy, results, patient_id, bed),
                daemon=True
            ).start()
            threading.Thread(
                target=_send_mongodb,
                args=(results, patient_id, bed),
                daemon=True
            ).start()

        return jsonify({'ok': True, 'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/captures', methods=['GET'])
def list_captures():
    today = __import__('datetime').date.today().isoformat()
    folder = CAPTURES_DIR / today
    if not folder.exists():
        return jsonify({'ok': True, 'captures': [], 'date': today})
    files = sorted(folder.glob('*.json'), reverse=True)
    captures = []
    for f in files[:50]:
        try:
            data = json.loads(f.read_text(encoding='utf-8'))
            data['image'] = f.stem + '.jpg'
            captures.append(data)
        except Exception:
            pass
    return jsonify({'ok': True, 'captures': captures, 'date': today})


@app.route('/api/stream/<int:cam_id>')
def stream(cam_id):
    """Flux MJPEG depuis une caméra locale (cam_id = index OpenCV)."""
    ok = cameras.open(cam_id)
    if not ok:
        return jsonify({'error': f'Caméra {cam_id} inaccessible'}), 503

    def generate():
        while True:
            frame = cameras.get_frame(cam_id)
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.033)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/stream/<int:cam_id>/close', methods=['POST'])
def close_stream(cam_id):
    cameras.close(cam_id)
    return jsonify({'ok': True})


@app.route('/api/train-online', methods=['POST'])
def train_online():
    """Fine-tune le modèle mouvement avec un nouveau frame labelisé (apprentissage continu)."""
    global _online_opt
    data = request.get_json(force=True)
    if not data or 'image' not in data or 'label' not in data:
        return jsonify({'error': 'Champs "image" et "label" requis'}), 400

    label = data['label']
    if label not in MOVEMENT_CLASS_MAP:
        return jsonify({'error': f'Label invalide: {label}. Valides: {list(MOVEMENT_CLASS_MAP)}'}), 400

    if engine.mv_model is None:
        return jsonify({'error': 'Modèle mouvement non chargé'}), 500

    _init_online_optimizer()

    try:
        img_bytes = base64.b64decode(data['image'])
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        tensor    = engine.transform(pil_img)
        label_idx = MOVEMENT_CLASS_MAP[label]

        with _train_lock:
            _replay_buf.append((tensor.clone(), label_idx))

            batch_size = min(8, len(_replay_buf))
            if batch_size < 2:
                return jsonify({'ok': True, 'skipped': True, 'reason': 'buffer insuffisant', 'buffer_size': len(_replay_buf)})

            indices  = np.random.choice(len(_replay_buf), batch_size, replace=False)
            batch    = [_replay_buf[i] for i in indices]
            imgs     = torch.stack([b[0] for b in batch]).to(engine.device)
            labels_t = torch.tensor([b[1] for b in batch], dtype=torch.long).to(engine.device)

            engine.mv_model.train()
            _online_opt.zero_grad()
            mv_logits, _ = engine.mv_model(imgs)
            loss = _online_crit(mv_logits, labels_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(engine.mv_model.parameters(), 1.0)
            _online_opt.step()
            engine.mv_model.eval()

            loss_val = float(loss.item())
            _train_stats['count']       += 1
            _train_stats['last_loss']    = round(loss_val, 4)
            _train_stats['buffer_size']  = len(_replay_buf)

            # Sauvegarder les poids mis à jour (toutes les 10 étapes pour limiter les I/O)
            if _train_stats['count'] % 10 == 0:
                torch.save({'model': engine.mv_model.state_dict()}, MOVEMENT_ONLINE_CKPT)
                print(f"[Online] Poids sauvegardés — étape {_train_stats['count']} — loss {loss_val:.4f}")

        return jsonify({
            'ok':          True,
            'label':       label,
            'loss':        _train_stats['last_loss'],
            'train_count': _train_stats['count'],
            'buffer_size': _train_stats['buffer_size'],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/training-stats')
def training_stats():
    return jsonify({'ok': True, **_train_stats})


# ═══════════════════════════════════════════════════════════════
# Capture pour entraînement
# ═══════════════════════════════════════════════════════════════

CAPTURE_TASKS = {
    'movement': (BASE_DIR / 'split',         ['STABLE', 'MOVE', 'AGGITATION']),
    'eye':      (BASE_DIR / 'split_eye',     ['open', 'closed']),
    'tete':     (BASE_DIR / 'split_tete',    ['tete_immobile', 'tete_bouge']),
    'finger':   (BASE_DIR / 'split_finger',  ['immobile', 'bouge']),
    'tube':     (BASE_DIR / 'split_tube',    ['tube_absent', 'tube_present']),
    'nose':     (BASE_DIR / 'split_nose',    ['no_bleeding', 'nose_bleeding']),
}


@app.route('/api/save-capture', methods=['POST'])
def save_capture():
    """Sauvegarde une image capturée avec son label dans le dossier d'entraînement."""
    data  = request.get_json(force=True)
    task  = data.get('task')
    label = data.get('label')
    image = data.get('image')

    if task not in CAPTURE_TASKS:
        return jsonify({'error': f'Tâche inconnue: {task}. Valides: {list(CAPTURE_TASKS)}'}), 400

    folder, valid_labels = CAPTURE_TASKS[task]
    if label not in valid_labels:
        return jsonify({'error': f'Label invalide "{label}". Valides: {valid_labels}'}), 400

    save_dir = folder / 'train' / label
    save_dir.mkdir(parents=True, exist_ok=True)

    ts    = int(time.time() * 1000)
    fname = save_dir / f'cap_{ts}.jpg'
    try:
        img_bytes = base64.b64decode(image)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        pil_img   = pil_img.resize((224, 224), Image.BILINEAR)
        pil_img.save(str(fname), 'JPEG', quality=90)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    count = len(list(save_dir.glob('*.jpg'))) + len(list(save_dir.glob('*.png')))
    print(f"[Capture] {task}/{label} — {fname.name} ({count} images)")
    return jsonify({'ok': True, 'label': label, 'task': task, 'count': count})


@app.route('/api/dataset-stats')
def dataset_stats():
    """Retourne le nombre d'images par tâche/classe."""
    stats = {}
    for task, (folder, labels) in CAPTURE_TASKS.items():
        stats[task] = {}
        for lbl in labels:
            d = folder / 'train' / lbl
            n = (len(list(d.glob('*.jpg'))) + len(list(d.glob('*.png')))) if d.exists() else 0
            stats[task][lbl] = n
    return jsonify({'ok': True, 'stats': stats})


_retrain_status = {'running': False, 'task': None, 'log': '', 'done': False, 'error': None}
_retrain_lock   = threading.Lock()


@app.route('/api/retrain', methods=['POST'])
def retrain():
    """Lance l'entraînement en arrière-plan (task = movement|eye|tete|finger|all)."""
    import subprocess
    global _retrain_status

    with _retrain_lock:
        if _retrain_status['running']:
            return jsonify({'error': 'Entraînement déjà en cours', 'task': _retrain_status['task']}), 409
        data = request.get_json(force=True) or {}
        task = data.get('task', 'movement')
        valid_tasks = ['movement', 'eye', 'tete', 'finger']
        if task not in valid_tasks and task != 'all':
            return jsonify({'error': f'Tâche invalide: {task}. Valides: {valid_tasks + ["all"]}'}), 400
        _retrain_status = {'running': True, 'task': task, 'log': '', 'done': False, 'error': None}

    def run_train():
        global _retrain_status
        tasks_to_run = valid_tasks if task == 'all' else [task]
        log = ''
        err = None
        try:
            for tk in tasks_to_run:
                log += f'\n=== {tk.upper()} ===\n'
                result = subprocess.run(
                    [sys.executable, str(BASE_DIR / 'icu_train.py'),
                     '--task', tk, '--epochs', '15', '--batch_size', '16'],
                    cwd=str(BASE_DIR), capture_output=True, text=True, timeout=7200,
                )
                log += result.stdout[-3000:] if result.stdout else ''
                if result.returncode != 0:
                    log += f'\nERREUR (code {result.returncode}):\n{result.stderr[-500:]}'
                else:
                    log += f'\nTerminé avec succès\n'
            engine._load_models()
            log += '\nModèles rechargés\n'
        except Exception as e:
            err = str(e)
            log += f'\nEXCEPTION: {e}'
        with _retrain_lock:
            _retrain_status.update({'running': False, 'done': True, 'log': log, 'error': err})
        print(f"[Retrain] Terminé — task={task}")

    threading.Thread(target=run_train, daemon=True).start()
    return jsonify({'ok': True, 'task': task})


@app.route('/api/retrain-status')
def retrain_status_route():
    return jsonify({'ok': True, **_retrain_status})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=5050)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()
    print(f"\n[ICU] ICU Detection API -> http://localhost:{args.port}/api/health")
    app.run(host=args.host, port=args.port, threaded=True)
