"""
ICU Patient Monitor - Modele generique ResNet-18
=================================================
Un seul modele utilise pour toutes les taches :
  movement : STABLE / MOVE / AGGITATION        (3 classes)
  eye      : open / closed                     (2 classes)
  tete     : tete_immobile / tete_bouge        (2 classes)
  finger   : immobile / bouge                  (2 classes)
"""

import torch
import torch.nn as nn
import torchvision.models as models

# Labels par tache
TASK_CLASSES = {
    'movement': ['STABLE', 'MOVE', 'AGGITATION'],
    'eye':      ['open', 'closed'],
    'tete':     ['tete_immobile', 'tete_bouge'],
    'finger':   ['immobile', 'bouge'],
}


class ICUClassifier(nn.Module):
    """
    ResNet-18 backbone + tete de classification generique.
    num_classes = nombre de classes pour la tache courante.
    """

    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        weights        = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet         = models.resnet18(weights=weights)
        self.backbone  = nn.Sequential(*list(resnet.children())[:-1])  # (B,512,1,1)
        self.head      = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = self.backbone(x).flatten(1)   # (B, 512)
        return self.head(feat)               # (B, num_classes)

    def predict_proba(self, x, device='cpu'):
        self.eval()
        with torch.no_grad():
            logits = self(x.to(device))
            return torch.softmax(logits, dim=1).cpu().numpy()


def freeze_backbone(model: ICUClassifier):
    for p in model.backbone.parameters():
        p.requires_grad = False

def unfreeze_backbone(model: ICUClassifier):
    for p in model.backbone.parameters():
        p.requires_grad = True

def count_params(model: nn.Module):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Params total={total:,}  trainable={trainable:,}")


if __name__ == '__main__':
    for task, classes in TASK_CLASSES.items():
        m = ICUClassifier(num_classes=len(classes), pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = m(x)
        print(f"Task {task:<10}: {len(classes)} classes  output={out.shape}")
