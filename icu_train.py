"""
ICU Patient Monitor - Pipeline d'entrainement multi-taches
===========================================================
Entraine un modele ResNet-18 pour l'une des 4 taches :

  --task movement  : STABLE / MOVE / AGGITATION        data: split/
  --task eye       : open / closed                     data: split_eye/
  --task tete      : tete_immobile / tete_bouge        data: split_tete/
  --task finger    : immobile / bouge                  data: split_finger/

Usage:
  python icu_train.py --task movement
  python icu_train.py --task eye    --epochs 20 --batch_size 32
  python icu_train.py --task tete
  python icu_train.py --task finger
"""

import sys
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, accuracy_score)

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from icu_dataset import get_dataloaders, MOVEMENT_CLASSES
from icu_model   import ICUClassifier, TASK_CLASSES, freeze_backbone, \
                        unfreeze_backbone, count_params

# Dossiers de donnees et de sorties par tache
TASK_DATA = {
    'movement': (BASE_DIR / 'split',        BASE_DIR / 'runs'),
    'eye':      (BASE_DIR / 'split_eye',    BASE_DIR / 'runs_eye'),
    'tete':     (BASE_DIR / 'split_tete',   BASE_DIR / 'runs_tete'),
    'finger':   (BASE_DIR / 'split_finger', BASE_DIR / 'runs_finger'),
}


# ── helpers ───────────────────────────────────────────────────────────────────
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def save_checkpoint(model, optimizer, epoch, val_acc, path):
    torch.save({'epoch': epoch, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'val_acc': val_acc}, path)

def plot_curves(history, save_dir: Path, task: str):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0].plot(epochs, history['val_loss'],   label='Valid Loss')
    axes[0].set_title(f'[{task}] Loss'); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(epochs, history['train_acc'], label='Train Acc')
    axes[1].plot(epochs, history['val_acc'],   label='Valid Acc')
    axes[1].set_title(f'[{task}] Accuracy'); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    p = save_dir / 'training_curves.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"[train] Courbes -> {p}")

def plot_cm(y_true, y_pred, classes, save_dir: Path, task: str):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(5, len(classes)), max(4, len(classes))))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(f'[{task}] Matrice de confusion (test)')
    ax.set_xlabel('Predit'); ax.set_ylabel('Reel')
    plt.tight_layout()
    p = save_dir / 'confusion_matrix.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"[train] Matrice de confusion -> {p}")


# ── epoch ─────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = total_ok = total_n = 0

    with torch.set_grad_enabled(train):
        for imgs, labels, _, _ in loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)
            loss   = criterion(logits, labels)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            total_ok   += (logits.argmax(1) == labels).sum().item()
            total_n    += imgs.size(0)

    return (total_loss / max(total_n, 1),
            total_ok   / max(total_n, 1))

def evaluate(model, loader, device, classes):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels, _, _ in loader:
            logits = model(imgs.to(device))
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())
    acc    = accuracy_score(labels_all, preds_all)
    f1     = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
    report = classification_report(labels_all, preds_all,
                                   target_names=classes, zero_division=0)
    return acc, f1, report, labels_all, preds_all


# ── training ──────────────────────────────────────────────────────────────────
def train(args):
    task   = args.task
    if task not in TASK_DATA:
        raise ValueError(f"Tache inconnue: {task}. Choisir parmi {list(TASK_DATA)}")

    data_root, out_dir = TASK_DATA[task]
    classes            = TASK_CLASSES[task]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"\n[train] Tache      : {task.upper()}")
    print(f"[train] Classes    : {classes}")
    print(f"[train] Device     : {device}")
    print(f"[train] Data root  : {data_root}")
    print(f"[train] Output     : {out_dir}")

    if not data_root.exists():
        raise RuntimeError(
            f"Dossier {data_root} introuvable.\n"
            f"Lancez d'abord : python prepare_datasets.py {task}"
        )

    loaders, datasets = get_dataloaders(
        str(data_root), batch_size=args.batch_size,
        img_size=224, balance_train=True, classes=classes)

    if len(datasets['train']) == 0:
        raise RuntimeError(f"Aucune image d'entrainement dans {data_root}/train/")

    model     = ICUClassifier(num_classes=len(classes), pretrained=True).to(device)
    count_params(model)

    freeze_backbone(model)
    WARMUP    = min(5, args.epochs // 3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr * 10, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_val  = 0.0
    best_ckpt = out_dir / 'best_model.pth'
    history   = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    no_improv = 0

    print(f"\n[train] Phase 1 - backbone gele ({WARMUP} epochs warmup)")
    print("=" * 65)

    for epoch in range(1, args.epochs + 1):
        if epoch == WARMUP + 1:
            print(f"\n[train] Phase 2 - fine-tune complet (epoch {epoch})")
            unfreeze_backbone(model)
            for g in optimizer.param_groups:
                g['lr'] = args.lr

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders['train'], criterion, optimizer, device, True)
        va_loss, va_acc = run_epoch(model, loaders['valid'], criterion, optimizer, device, False)
        scheduler.step(va_acc)
        dt = time.time() - t0

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(va_acc)

        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"acc  {tr_acc:.4f}/{va_acc:.4f} | "
              f"lr={lr_now:.2e} | {dt:.1f}s")

        if va_acc > best_val:
            best_val = va_acc
            save_checkpoint(model, optimizer, epoch, va_acc, best_ckpt)
            print(f"         >> Meilleur modele sauvegarde (val_acc={va_acc:.4f})")
            no_improv = 0
        else:
            no_improv += 1

        if no_improv >= args.patience:
            print(f"[train] Early stopping a l'epoch {epoch}"); break

    # Test final
    print(f"\n[train] Evaluation finale sur le test set ...")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    test_acc, test_f1, report, y_true, y_pred = evaluate(
        model, loaders['test'], device, classes)

    print("\n" + "=" * 65)
    print(f"  TEST accuracy : {test_acc:.4f}")
    print(f"  TEST F1-score : {test_f1:.4f}")
    print("\nRapport de classification:")
    print(report)

    plot_curves(history, out_dir, task)
    plot_cm(y_true, y_pred, classes, out_dir, task)

    with open(out_dir / 'test_report.txt', 'w') as f:
        f.write(f"Tache     : {task}\n")
        f.write(f"Classes   : {classes}\n")
        f.write(f"Accuracy  : {test_acc:.4f}\n")
        f.write(f"F1-score  : {test_f1:.4f}\n\n")
        f.write(report)

    print(f"\n[train] Artefacts sauvegardes dans : {out_dir}")
    print(f"[train] Meilleur modele           : {best_ckpt}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ICU Monitor - Entrainement')
    parser.add_argument('--task',       type=str, default='movement',
                        choices=['movement', 'eye', 'tete', 'finger'])
    parser.add_argument('--epochs',     type=int,   default=25)
    parser.add_argument('--batch_size', type=int,   default=16)
    parser.add_argument('--lr',         type=float, default=1e-4)
    parser.add_argument('--patience',   type=int,   default=8)
    args = parser.parse_args()
    train(args)
