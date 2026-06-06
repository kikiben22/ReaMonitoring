# ENTRAINEMENT NOSE BLEEDING MODEL -- REA Monitor (v2 - KFold + frozen base)
# Dataset : C:/Users/DELL/Desktop/detection/data/NOSE BLEEDING
# Classes  : Non assignement (non) / Oui assignement (oui)
# Sortie   : ml-service/models/nose_model.pth

import os, sys, time, random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def stratified_kfold(paths, labels, n_splits=5, seed=42):
    """K-Fold stratifie sans sklearn."""
    random.seed(seed)
    classes = sorted(set(labels))
    # Grouper par classe
    groups = {c: [(p, l) for p, l in zip(paths, labels) if l == c] for c in classes}
    for g in groups.values():
        random.shuffle(g)
    # Creer les folds
    folds = [[] for _ in range(n_splits)]
    for g in groups.values():
        for i, item in enumerate(g):
            folds[i % n_splits].append(item)
    # Generer train/val indices
    splits = []
    for k in range(n_splits):
        val   = folds[k]
        train = [item for j, f in enumerate(folds) if j != k for item in f]
        tr_p, tr_l = zip(*train) if train else ([], [])
        vl_p, vl_l = zip(*val)   if val   else ([], [])
        splits.append((list(tr_p), list(tr_l), list(vl_p), list(vl_l)))
    return splits

DATA_DIR   = r"C:\Users\DELL\Desktop\detection\data\NOSE BLEEDING"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUT_MODEL  = os.path.join(MODELS_DIR, "nose_model.pth")

IMG_SIZE   = 112
BATCH_SIZE = 4      # tres petit batch
EPOCHS     = 30
LR         = 1e-3
N_FOLDS    = 5      # K-Fold pour maximiser les 39 images
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_MAP = {
    "Non assignement": "non",
    "Oui assignement": "oui",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}

def log(msg): print(f"[NOSE] {msg}", flush=True)

# Augmentation forte
train_tf = T.Compose([
    T.Resize((IMG_SIZE + 24, IMG_SIZE + 24)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(),
    T.RandomRotation(25),
    T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.1),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.2),
])
val_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class NoseDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths; self.labels = labels; self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]

def collect():
    classes = sorted(CLASS_MAP.values())
    c2i = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for folder, cls in CLASS_MAP.items():
        p = os.path.join(DATA_DIR, folder)
        if not os.path.exists(p):
            log(f"ATTENTION : {p} introuvable")
            continue
        for f in os.listdir(p):
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(p, f))
                labels.append(c2i[cls])
    log(f"Classes : {classes}")
    log(f"Images  : {len(paths)}  (non={labels.count(0)}  oui={labels.count(1)})")
    return paths, labels, classes

def build_model(num_classes):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    # Geler TOUT le backbone - seulement le classifier s'entraine
    for p in m.features.parameters():
        p.requires_grad = False
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(m.last_channel, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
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
    return loss_sum / max(total, 1), 100 * correct / max(total, 1)

def main():
    log(f"Device  : {DEVICE}")
    paths, labels, classes = collect()

    if len(paths) == 0:
        log("ERREUR : aucune image trouvee"); sys.exit(1)

    # Poids de classe pour compenser le desequilibre (13 non vs 26 oui)
    n_non = labels.count(0); n_oui = labels.count(1)
    w_non = len(labels) / (2 * n_non)
    w_oui = len(labels) / (2 * n_oui)
    class_weights = torch.tensor([w_non, w_oui], dtype=torch.float).to(DEVICE)
    log(f"Poids   : non={w_non:.2f}  oui={w_oui:.2f}")

    # K-Fold Stratified (sans sklearn)
    splits = stratified_kfold(paths, labels, n_splits=N_FOLDS)
    fold_accs = []
    best_overall = 0.0
    best_state   = None

    log(f"\n{N_FOLDS}-Fold Cross Validation — {EPOCHS} epochs/fold\n" + "="*55)

    for fold, (tr_paths, tr_labels, vl_paths, vl_labels) in enumerate(splits, 1):
        log(f"\nFold {fold}/{N_FOLDS}  train={len(tr_paths)}  val={len(vl_paths)}")

        tr_ds = NoseDataset(tr_paths, tr_labels, train_tf)
        vl_ds = NoseDataset(vl_paths, vl_labels, val_tf)
        tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        vl_ld = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model     = build_model(len(classes))
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                               lr=LR, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_fold = 0.0
        for ep in range(1, EPOCHS + 1):
            run_epoch(model, tr_ld, criterion, optimizer)
            scheduler.step()
            _, vl_acc = run_epoch(model, vl_ld, criterion)
            if vl_acc > best_fold:
                best_fold = vl_acc
                fold_state = {k: v.clone() for k, v in model.state_dict().items()}

        fold_accs.append(best_fold)
        log(f"  Fold {fold} meilleure val_acc = {best_fold:.1f}%")

        if best_fold > best_overall:
            best_overall = best_fold
            best_state   = fold_state

    avg = sum(fold_accs) / len(fold_accs)
    log(f"\n{'='*55}")
    log(f"Moyenne K-Fold : {avg:.1f}%  |  Meilleure : {best_overall:.1f}%")

    # Sauvegarder le meilleur modele
    torch.save({"model_state": best_state, "classes": classes,
                "img_size": IMG_SIZE, "val_acc": best_overall,
                "fold_accs": fold_accs, "avg_acc": avg}, OUT_MODEL)

    log(f"\nModele sauvegarde -> {OUT_MODEL}")
    log(f"Classes : {classes}")
    log(f"Conseil : ajouter plus d'images pour ameliorer la precision")

if __name__ == "__main__":
    main()
