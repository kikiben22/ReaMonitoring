"""
Modele TubeDetector - Detection + Localisation tube d'intubation
================================================================
Architecture : ResNet-18 backbone partage
  - classifier_head : Linear(512, 2)       -> tube_present / tube_absent
  - localizer_head  : Linear(512, 4)+Sig   -> [x1,y1,x2,y2] normalises [0,1]
"""

import torch
import torch.nn as nn
import torchvision.models as models

TUBE_CLASSES = ["tube_absent", "tube_present"]


class TubeDetector(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet  = models.resnet18(weights=weights)

        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # -> (B,512,1,1)

        self.classifier_head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

        self.localizer_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid(),   # coordonnees normalisees [0,1]
        )

    def forward(self, x):
        feat  = self.backbone(x).flatten(1)     # (B, 512)
        cls   = self.classifier_head(feat)       # (B, 2)
        bbox  = self.localizer_head(feat)        # (B, 4)
        return cls, bbox

    def predict(self, x, device="cpu"):
        self.eval()
        with torch.no_grad():
            cls, bbox = self(x.to(device))
            probs = torch.softmax(cls, dim=1).cpu().numpy()[0]
            idx   = int(probs.argmax())
            box   = bbox.cpu().numpy()[0]
        return {
            "label": TUBE_CLASSES[idx],
            "prob":  float(probs[idx]),
            "probs": {c: float(probs[i]) for i, c in enumerate(TUBE_CLASSES)},
            "bbox":  box.tolist() if idx == 1 else None,  # bbox seulement si tube present
        }
