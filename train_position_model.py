# ENTRAINEMENT POSITION MODEL -- REA Monitor
# Classes  : allonge (patient dans lit) / decouvert (patient decouvert)
# Sortie   : ml-service/models/position_model.pth

import os, sys, time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

DATA_DIR   = r"C:\Users\DELL\Desktop\detection\data\position"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUT_MODEL  = os.path.join(MODELS_DIR, "position_model.pth")

IMG_SIZE   = 112
BATCH_SIZE = 16
EPOCHS     = 25
LR         = 1e-3
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(MODELS_DIR, exist_ok=True)

def log(msg): print(f"[POSITION] {msg}", flush=True)

train_tf = T.Compose([
    T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_data():
    train_dir = os.path.join(DATA_DIR, "train")
    valid_dir = os.path.join(DATA_DIR, "valid")
    if not os.path.exists(valid_dir):
        valid_dir = os.path.join(DATA_DIR, "val")
    test_dir = os.path.join(DATA_DIR, "test")
    if not os.path.exists(train_dir):
        log(f"ERREUR : {train_dir} introuvable"); sys.exit(1)
    train_ds = ImageFolder(train_dir, transform=train_tf)
    valid_ds = ImageFolder(valid_dir, transform=val_tf) if os.path.exists(valid_dir) else None
    test_ds  = ImageFolder(test_dir,  transform=val_tf) if os.path.exists(test_dir)  else None
    log(f"Classes : {train_ds.classes}")
    log(f"Train   : {len(train_ds)} images")
    if valid_ds: log(f"Valid   : {len(valid_ds)} images")
    return train_ds, valid_ds, test_ds, train_ds.classes

def build_model(num_classes):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.last_channel, 256),
        nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_classes),
    )
    return m.to(DEVICE)

def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            if train: optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, lbls)
            if train: loss.backward(); optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct  += (out.argmax(1) == lbls).sum().item()
            total    += imgs.size(0)
    return loss_sum / max(total,1), 100 * correct / max(total,1)

def main():
    log(f"Device  : {DEVICE}")
    train_ds, valid_ds, test_ds, classes = load_data()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0) if valid_ds else None

    model     = build_model(len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    log(f"\nEntrainement -- {EPOCHS} epochs\n" + "-"*50)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        _, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        scheduler.step()
        if valid_loader:
            _, vl_acc = run_epoch(model, valid_loader, criterion)
            log(f"Ep {ep:02d}/{EPOCHS}  train={tr_acc:.1f}%  val={vl_acc:.1f}%  ({time.time()-t0:.1f}s)")
            save_acc = vl_acc
        else:
            log(f"Ep {ep:02d}/{EPOCHS}  train={tr_acc:.1f}%  ({time.time()-t0:.1f}s)")
            save_acc = tr_acc
        if save_acc > best_acc:
            best_acc = save_acc
            torch.save({"model_state": model.state_dict(), "classes": classes,
                        "img_size": IMG_SIZE, "val_acc": best_acc, "epoch": ep}, OUT_MODEL)
            log(f"  >> Sauvegarde position_model.pth  acc={best_acc:.1f}%")

    log(f"\nModele -> {OUT_MODEL}  |  Classes: {classes}  |  Acc: {best_acc:.1f}%")

if __name__ == "__main__":
    main()
