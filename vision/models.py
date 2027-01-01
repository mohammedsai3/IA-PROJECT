"""Modèles de vision : CNN from scratch (C3) et modèle pré-entraîné (C3)."""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path
from torchvision import models as tv_models

from vision import config


class SmallCNN(nn.Module):
    """CNN from scratch : 4 blocs convolution -> ReLU -> maxpool, puis GAP."""

    def __init__(self, num_classes: int = len(config.CLASSES)):
        super().__init__()
        def block(cin: int, cout: int):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(
    kind: str,
    num_classes: int = len(config.CLASSES),
    pretrained: bool = True,
) -> nn.Module:
    """Construit un modèle.

    kind = 'cnn' (from scratch) ou 'resnet18' ou 'efficientnet_b0'.
    pretrained=False évite le téléchargement (utile pour les tests).
    """
    if kind == "cnn":
        return SmallCNN(num_classes)
    if kind == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if kind == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Modèle inconnu : {kind}. Utiliser cnn, resnet18 ou efficientnet_b0.")


def find_last_conv(model: nn.Module) -> tuple[str, nn.Conv2d]:
    """Dernière couche de convolution : la cible de Grad-CAM."""
    last = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last = (name, module)
    if last is None:
        raise ValueError("Le modèle n'a aucune couche de convolution.")
    return last


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    kind: str,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "architecture": kind,
        "classes": config.CLASSES,
        "img_size": config.IMG_SIZE,
        "state_dict": model.state_dict(),
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Charge un modèle sauvegardé par save_checkpoint, sans téléchargement."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["architecture"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
