# ENTRAINEMENT BODY MODEL -- REA Monitor
# Dataset : C:/Users/DELL/Desktop/detection/data/body/split
# Classes  : AGGITATION / MOVE / STABLE
# Sortie   : ml-service/models/body_model.pth

import os, sys, time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

DATA_DIR   = r"C:\Users\DELL\Desktop\detection\data\body\split"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUT_MODEL  = os.path.join(MODELS_DIR, "body_model.pth")

IMG_SIZE   = 112
BATCH_SIZE = 16   # petit batch car peu d'images
EPOCHS     = 30   # plus d'epochs pour compenser le petit dataset
LR         = 5e-4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(MODELS_DIR, exist_ok=True)

def log(msg): print(f"[BODY] {msg}", flush=True)

# Augmentation forte car seulement 240 images
train_tf = T.Compose([
    T.Resize((IMG_SIZE + 24, IMG_SIZE + 24)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(p=0.2),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    T.RandomGrayscale(p=0.1),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.2),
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
        log(f"ERREUR : dossier train introuvable -> {train_dir}")
        sys.exit(1)

    train_ds = ImageFolder(train_dir, transform=train_tf)
    valid_ds = ImageFolder(valid_dir, transform=val_tf) if os.path.exists(valid_dir) else None
    test_ds  = ImageFolder(test_dir,  transform=val_tf) if os.path.exists(test_dir)  else None

    log(f"Classes : {train_ds.classes}")
    log(f"Train   : {len(train_ds)} images")
    if valid_ds: log(f"Valid   : {len(valid_ds)} images")
    if test_ds:  log(f"Test    : {len(test_ds)} images")
    return train_ds, valid_ds, test_ds, train_ds.classes

def build_model(num_classes):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(m.last_channel, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return m.to(DEVICE)

def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if train: optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if train: loss.backward(); optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, 100 * correct / total

def main():
    log(f"Device  : {DEVICE}")
    log(f"Dataset : {DATA_DIR}")

    train_ds, valid_ds, test_ds, classes = load_data()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0) if valid_ds else None

    model     = build_model(len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    log(f"\nEntrainement -- {EPOCHS} epochs\n" + "-"*50)

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        scheduler.step()

        if valid_loader:
            vl_loss, vl_acc = run_epoch(model, valid_loader, criterion)
            log(f"Ep {ep:02d}/{EPOCHS}  train={tr_acc:.1f}%  val={vl_acc:.1f}%  ({time.time()-t0:.1f}s)")
            save_acc = vl_acc
        else:
            log(f"Ep {ep:02d}/{EPOCHS}  train={tr_acc:.1f}%  ({time.time()-t0:.1f}s)")
            save_acc = tr_acc

        if save_acc > best_acc:
            best_acc = save_acc
            torch.save({"model_state": model.state_dict(), "classes": classes,
                        "img_size": IMG_SIZE, "val_acc": best_acc, "epoch": ep}, OUT_MODEL)
            log(f"  >> Sauvegarde body_model.pth  acc={best_acc:.1f}%")

    if test_ds:
        ckpt = torch.load(OUT_MODEL, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        _, test_acc = run_epoch(model, test_loader, criterion)
        log(f"\nTEST FINAL : {test_acc:.1f}%")

    log(f"\nModele sauvegarde -> {OUT_MODEL}")
    log(f"Classes : {classes}")
    log(f"Meilleure acc : {best_acc:.1f}%")

if __name__ == "__main__":
    main()
